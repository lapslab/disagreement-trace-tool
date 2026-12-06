"""Minimal LLM coding helpers for the Part 3 experiment package.

Supports Ollama (default) and OpenAI / Anthropic API backends. Prompt text and
parsing stay identical across backends; only the transport changes.
"""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from typing import Any

_CODE_DICT_RE = re.compile(r"\{[^}]+\}")

# Backend state (configured by run_experiment before any calls).
BACKEND = "ollama"  # "ollama" | "api"
OPENAI_MODEL = "gpt-5.5"
ANTHROPIC_MODEL = "claude-haiku-4-5"
# gpt-5.5: use "none" so temperature/seed work and hidden reasoning stays off.
OPENAI_REASONING_EFFORT = "none"
OPENAI_USE_TEMPERATURE = True
OPENAI_USE_SEED = True
MAX_COST_USD: float | None = None

# Pricing per million tokens (input / output).
PRICE_GPT5_IN = 5.0
PRICE_GPT5_OUT = 25.0
PRICE_HAIKU_IN = 1.0
PRICE_HAIKU_OUT = 5.0


@dataclass
class CallUsage:
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class UsageTracker:
    calls: list[CallUsage] = field(default_factory=list)

    def add(self, u: CallUsage) -> None:
        self.calls.append(u)
        if MAX_COST_USD is not None and self.total_cost() > MAX_COST_USD:
            raise SystemExit(
                f"FATAL: cumulative cost ${self.total_cost():.4f} exceeded "
                f"--max-cost ${MAX_COST_USD:.4f} after {len(self.calls)} calls"
            )

    def total_input(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    def total_output(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    def total_reasoning(self) -> int:
        return sum(c.reasoning_tokens for c in self.calls)

    def total_cost(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    def by_model(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for c in self.calls:
            slot = out.setdefault(
                c.model,
                {"calls": 0, "input": 0, "output": 0, "reasoning": 0, "cost": 0.0},
            )
            slot["calls"] += 1
            slot["input"] += c.input_tokens
            slot["output"] += c.output_tokens
            slot["reasoning"] += c.reasoning_tokens
            slot["cost"] += c.cost_usd
        return out


USAGE = UsageTracker()
_openai_client = None
_anthropic_client = None


def reset_usage() -> None:
    global USAGE
    USAGE = UsageTracker()


def _price_for(model: str) -> tuple[float, float]:
    if model.startswith("gpt-5") or model.startswith("gpt-4"):
        return PRICE_GPT5_IN, PRICE_GPT5_OUT
    if "haiku" in model or model.startswith("claude"):
        return PRICE_HAIKU_IN, PRICE_HAIKU_OUT
    return PRICE_GPT5_IN, PRICE_GPT5_OUT


def _cost(model: str, inp: int, out: int) -> float:
    pin, pout = _price_for(model)
    return (inp / 1_000_000.0) * pin + (out / 1_000_000.0) * pout


def extract_and_complete_code(text_output: str, codebook_dict: dict) -> dict:
    labels = list(codebook_dict.keys())
    match = _CODE_DICT_RE.search(text_output)
    if not match:
        return {k: 0 for k in labels}
    try:
        extracted = ast.literal_eval(match.group())
        return {k: int(extracted.get(k, 0) or 0) for k in labels}
    except (ValueError, SyntaxError, TypeError):
        return {k: 0 for k in labels}


def _generate_ollama(model: str, messages: list[dict], options: dict | None = None) -> str:
    import ollama

    options = options or {}
    resp = ollama.chat(model=model, messages=messages, options=options)
    return resp["message"]["content"]


def _get_openai():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI

        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("FATAL: OPENAI_API_KEY is not set")
        _openai_client = OpenAI()
    return _openai_client


def _get_anthropic():
    global _anthropic_client
    if _anthropic_client is None:
        from anthropic import Anthropic

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("FATAL: ANTHROPIC_API_KEY is not set")
        _anthropic_client = Anthropic()
    return _anthropic_client


def _is_openai_model(model: str) -> bool:
    return model.startswith("gpt-") or model.startswith("o1") or model.startswith("o3")


def _is_anthropic_model(model: str) -> bool:
    return model.startswith("claude")


def _generate_openai(model: str, messages: list[dict], options: dict | None = None) -> str:
    options = options or {}
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "reasoning_effort": OPENAI_REASONING_EFFORT,
    }
    if OPENAI_USE_TEMPERATURE and "temperature" in options:
        kwargs["temperature"] = options["temperature"]
    if OPENAI_USE_SEED and "seed" in options:
        kwargs["seed"] = options["seed"]

    resp = _get_openai().chat.completions.create(**kwargs)
    usage = resp.usage
    inp = int(getattr(usage, "prompt_tokens", 0) or 0)
    out = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = int(getattr(details, "reasoning_tokens", 0) or 0) if details else 0
    cost = _cost(model, inp, out)
    USAGE.add(
        CallUsage(
            provider="openai",
            model=model,
            input_tokens=inp,
            output_tokens=out,
            reasoning_tokens=reasoning,
            cost_usd=cost,
        )
    )
    content = resp.choices[0].message.content
    return content or ""


def _generate_anthropic(model: str, messages: list[dict], options: dict | None = None) -> str:
    options = options or {}
    system_parts = [m["content"] for m in messages if m.get("role") == "system"]
    user_msgs = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m.get("role") in ("user", "assistant")
    ]
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": 4096,
        "messages": user_msgs,
    }
    if system_parts:
        kwargs["system"] = "\n\n".join(system_parts)
    # Typed SDK 1.5 may omit temperature; pass via extra_body for Ollama parity.
    if "temperature" in options:
        kwargs["extra_body"] = {"temperature": options["temperature"]}

    resp = _get_anthropic().messages.create(**kwargs)
    inp = int(resp.usage.input_tokens or 0)
    out = int(resp.usage.output_tokens or 0)
    cost = _cost(model, inp, out)
    USAGE.add(
        CallUsage(
            provider="anthropic",
            model=model,
            input_tokens=inp,
            output_tokens=out,
            reasoning_tokens=0,
            cost_usd=cost,
        )
    )
    parts = []
    for block in resp.content:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    return "".join(parts)


def generate(model: str, messages: list[dict], options: dict | None = None) -> str:
    """Generate a completion. Same message format for all backends."""
    if BACKEND == "ollama":
        return _generate_ollama(model, messages, options)
    if BACKEND == "api":
        if _is_openai_model(model):
            return _generate_openai(model, messages, options)
        if _is_anthropic_model(model):
            return _generate_anthropic(model, messages, options)
        raise SystemExit(f"FATAL: unknown API model '{model}'")
    raise SystemExit(f"FATAL: unknown backend '{BACKEND}'")


def probe_openai_capabilities(model: str = OPENAI_MODEL) -> dict[str, Any]:
    """Probe which gpt-5 options carry over from Ollama. Returns a report dict."""
    client = _get_openai()
    report: dict[str, Any] = {
        "model": model,
        "reasoning_effort_tried": [],
        "reasoning_effort_accepted": None,
        "temperature_0.4": None,
        "seed": None,
    }

    for effort in ("none", "minimal", "low", "medium", "high"):
        report["reasoning_effort_tried"].append(effort)
        try:
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Reply with exactly: OK"}],
                max_completion_tokens=128,
                reasoning_effort=effort,
            )
            report["reasoning_effort_accepted"] = effort
            break
        except Exception as e:
            msg = str(e)
            report.setdefault("reasoning_effort_errors", {})[effort] = msg[:200]
            # Only treat explicit unsupported-value errors as a real rejection of this
            # effort level; retry once on transient / token-limit flukes.
            if "does not support" in msg or "Unsupported value" in msg:
                continue
            try:
                client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": "Reply with exactly: OK"}],
                    max_completion_tokens=256,
                    reasoning_effort=effort,
                )
                report["reasoning_effort_accepted"] = effort
                report["reasoning_effort_retried"] = effort
                break
            except Exception as e2:
                report["reasoning_effort_errors"][effort] = str(e2)[:200]

    effort = report["reasoning_effort_accepted"]
    if effort is None:
        return report

    try:
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            max_completion_tokens=128,
            reasoning_effort=effort,
            temperature=0.4,
        )
        report["temperature_0.4"] = "accepted"
    except Exception as e:
        report["temperature_0.4"] = f"rejected: {str(e)[:160]}"

    try:
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            max_completion_tokens=128,
            reasoning_effort=effort,
            seed=42,
        )
        report["seed"] = "accepted"
    except Exception as e:
        report["seed"] = f"rejected: {str(e)[:160]}"

    return report
