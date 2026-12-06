import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(7.2, 2.7))
ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
FS=6.4; FS_S=5.7
def box(x,y,w,h,text,fc="#F2F2F2",ec="#444444",fs=FS,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.25,rounding_size=0.8",fc=fc,ec=ec,lw=0.9))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fs,fontweight="bold" if bold else "normal",linespacing=1.15)
def arrow(x1,y1,x2,y2,lw=0.9,color="#333333",cs="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=8,lw=lw,color=color,connectionstyle=cs,shrinkA=0,shrinkB=0))

# Row 1 (y 26..36)
box(1,27,15,9,"Codebook\nrefined or\nminimal",fc="#E8EEF7",bold=True)
box(22,31.5,15,5.5,"Agent A\nQwen 2.5 7B",fc="#EAF4EA")
box(22,24.5,15,5.5,"Agent B\nLlama 3.1 8B",fc="#EAF4EA")
box(43,27,15,9,"Independent\nlabels and\nrationales")
box(64,27,16,9,"Reviser\nQwen 2.5 14B\nsmallest edits",fc="#FBEFE6",bold=True)
box(86,27,13,9,"Score vs\nheld-out\nhuman labels")
arrow(16,31.5,22,34.2); arrow(16,31.5,22,27.2)
arrow(37,34.2,43,31.5); arrow(37,27.2,43,31.5)
arrow(58,31.5,64,31.5); arrow(80,31.5,86,31.5)

# loop back UNDER row 1: reviser bottom -> codebook bottom
ax.plot([72,72,8.5,8.5],[27,19.5,19.5,27],color="#333333",lw=0.9,solid_capstyle="round")
ax.add_patch(FancyArrowPatch((8.5,20.5),(8.5,27),arrowstyle="-|>",mutation_scale=8,lw=0.9,color="#333333",shrinkA=0,shrinkB=0))
ax.text(40,21.2,"revised codebook, 5 rounds",ha="center",va="bottom",fontsize=FS_S,style="italic")

# Row 2 (y 2..10): signals + anchors
ax.text(50,14.6,"signals that pick contested cases (7 conditions: each alone, each pair, all three)",ha="center",va="center",fontsize=FS_S,style="italic")
sw=17.5; xs=[27.5,47,66.5]
box(xs[0],3,sw,8,"Label\nagents assigned\ndifferent labels",fc="#FFF7E0",fs=6)
box(xs[1],3,sw,8,"Reasoning\nrationales far apart\nin embedding space",fc="#FFF7E0",fs=6)
box(xs[2],3,sw,8,"Ambiguity\nutterance near a\nwrong neighbour",fc="#FFF7E0",fs=6)
box(86,3,13,8,"Anchors\nboth agents\nagree",fs=6)
for x in xs: arrow(x+sw/2,11,72,27,lw=0.7,color="#8A8A8A")
arrow(92.5,11,78,27,lw=0.7,color="#8A8A8A")
ax.text(xs[2]+sw/2,1.6,"uses human labels for selection only",ha="center",va="top",fontsize=5.1,color="#7A4E00")

fig.savefig("revision_flow.pdf",bbox_inches="tight",pad_inches=0.02)
print("ok")
