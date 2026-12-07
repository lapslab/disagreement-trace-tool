#!/usr/bin/env python3
"""Figure 1: the coding and revision loop (revision_flow_n.pdf in the paper)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_PDF = Path(__file__).resolve().parent / "revision_flow_n.pdf"

fig, ax = plt.subplots(figsize=(7.2, 2.25))
ax.set_xlim(0, 100)
ax.set_ylim(1, 39)
ax.axis("off")
FS = 6.4
FS_S = 5.7


def box(x, y, w, h, text, fc="#F2F2F2", ec="#444444", fs=FS, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(x1, y1, x2, y2, lw=0.9, color="#333333"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                 lw=lw, color=color, shrinkA=0, shrinkB=0))


# Row 1: codebook -> two agents -> labels -> reviser -> score
box(1, 27, 15, 9, "Codebook\nrefined or\nminimal", fc="#E8EEF7", bold=True)
box(21, 31.7, 17, 6.4, "Agent A\nQwen 2.5 7B\nor GPT-5.5", fc="#EAF4EA")
box(21, 24.2, 17, 6.4, "Agent B\nLlama 3.1 8B\nor Claude Haiku 4.5", fc="#EAF4EA")
box(43, 27, 15, 9, "Independent\nlabels and\nrationales")
box(63, 27, 17, 9, "Reviser\nQwen 2.5 14B\nor GPT-5.5\nsmallest edits", fc="#FBEFE6", bold=True)
box(85.5, 27, 13.5, 9, "Score vs\nreference\nhuman labels")
arrow(16, 31.5, 21, 34.9)
arrow(16, 31.5, 21, 27.4)
arrow(38, 34.9, 43, 31.5)
arrow(38, 27.4, 43, 31.5)
arrow(58, 31.5, 63, 31.5)
arrow(80, 31.5, 85.5, 31.5)

# Loop back from the reviser to the codebook
ax.plot([71.5, 71.5, 8.5, 8.5], [27, 20.5, 20.5, 27], color="#333333", lw=0.9,
        solid_capstyle="round")
ax.add_patch(FancyArrowPatch((8.5, 21.5), (8.5, 27), arrowstyle="-|>", mutation_scale=8,
                             lw=0.9, color="#333333", shrinkA=0, shrinkB=0))
ax.text(40, 21.2, "revised codebook, 5 rounds", ha="center", va="bottom", fontsize=FS_S,
        style="italic")

# Row 2: the three signals and the anchors
ax.text(1.5, 12.5, "Signals pick the\ncontested cases.\nSeven conditions:\neach alone, each\npair, all three.",
        ha="left", va="center", fontsize=FS_S, style="italic", linespacing=1.25)
sw = 17.5
xs = [27.5, 47, 66.5]
box(xs[0], 6, sw, 8, "Label\nagents assigned\ndifferent labels", fc="#FFF7E0", fs=6)
box(xs[1], 6, sw, 8, "Reasoning\nrationales far apart\nin embedding space", fc="#FFF7E0", fs=6)
box(xs[2], 6, sw, 8, "Ambiguity\nutterance near a\nwrong neighbor", fc="#FFF7E0", fs=6)
box(86, 6, 13, 8, "Anchors\nboth agents\nagree", fs=6)
for x in xs:
    arrow(x + sw / 2, 14, 71.5, 27, lw=0.7, color="#8A8A8A")
arrow(92.5, 14, 77.5, 27, lw=0.7, color="#8A8A8A")
ax.text(xs[2] + sw / 2, 4.4, "uses human labels for selection only", ha="center", va="top",
        fontsize=5.1, color="#7A4E00")

fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.02)
print(f"Saved {OUT_PDF.name}")
