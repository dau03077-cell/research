from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


OUT = Path("paper_figures")
OUT.mkdir(exist_ok=True)
BLUE = "#1f4e79"
TEAL = "#168aad"
ORANGE = "#e76f51"
GREEN = "#2a9d8f"
RED = "#c44536"
GRAY = "#5c677d"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight")
    plt.close(fig)


stages = np.array([1, 2, 3])

fig, ax = plt.subplots(figsize=(7.2, 4.0))
for label, values, color in (("id_0", [100, 50, 18.75], BLUE),
                             ("id_1", [18.75, 100, 31.25], TEAL),
                             ("id_2", [31.25, 12.5, 100], ORANGE)):
    ax.plot(stages, values, marker="o", linewidth=2.5, label=label, color=color)
ax.set_xticks(stages)
ax.set_ylim(0, 110)
ax.set_xlabel("Training stage")
ax.set_ylabel("Query WSR (%)")
ax.set_title("Codeword no-replay: stage-wise identity WSR")
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.28))
save(fig, "codeword_wsr.png")

fig, ax = plt.subplots(figsize=(7.2, 3.8))
labels = ["M0", "Stage 1", "Stage 2", "Stage 3"]
values = [92.62, 92.70, 92.88, 92.84]
colors = [GRAY, BLUE, TEAL, ORANGE]
bars = ax.bar(labels, values, color=colors, width=0.62)
ax.set_ylim(92.4, 93.05)
ax.set_ylabel("Clean accuracy (%)")
ax.set_title("Clean utility remains stable across codeword stages")
ax.grid(axis="y", alpha=0.25)
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value:.2f}%", ha="center", va="bottom", fontsize=9)
save(fig, "clean_accuracy.png")

fig, ax = plt.subplots(figsize=(7.4, 4.3))
methods = ["Replay", "No-replay", "Proposed"]
ids = ["ID0", "ID1", "ID2"]
data = np.array([[38, 80, 62], [0, 0, 100], [74, 50, 82]])
x = np.arange(len(methods))
width = 0.24
for j, (identity, color) in enumerate(zip(ids, [BLUE, TEAL, ORANGE])):
    ax.bar(x + (j - 1) * width, data[:, j], width, label=identity, color=color)
ax.set_xticks(x, methods)
ax.set_ylim(0, 110)
ax.set_ylabel("Final query WSR (%)")
ax.set_title("Final legal-identity recovery across lineage methods")
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False, ncol=3)
save(fig, "lineage_method_comparison.png")

fig, ax = plt.subplots(figsize=(7.0, 3.8))
methods = ["Replay", "No-replay", "Proposed", "Codeword\nno-replay"]
values = [100, 30, 100, 100]
bars = ax.bar(methods, values, color=[RED, ORANGE, RED, RED], width=0.62)
ax.set_ylim(0, 110)
ax.set_ylabel("Decoy acceptance (%)")
ax.set_title("Decoy diagnostics reported in the repository")
ax.grid(axis="y", alpha=0.25)
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 2, f"{value:.0f}%", ha="center", va="bottom")
save(fig, "decoy_diagnostics.png")


def box(ax, xy, text, color, width=0.22, height=0.14):
    patch = FancyBboxPatch(xy, width, height, boxstyle="round,pad=0.012,rounding_size=0.02",
                           facecolor=color, edgecolor="white", linewidth=1.5, alpha=0.96)
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", color="white", fontsize=9, wrap=True)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                 linewidth=1.8, color=GRAY, connectionstyle="arc3,rad=0.0"))


fig, ax = plt.subplots(figsize=(8.0, 3.8))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
box(ax, (0.03, 0.42), "M0\nclean model", BLUE)
box(ax, (0.28, 0.42), "Stage-wise\ntraining", TEAL)
box(ax, (0.53, 0.62), "Legal queries\n(id_0...id_t)", GREEN)
box(ax, (0.53, 0.22), "Decoys\n(unissued IDs)", ORANGE)
box(ax, (0.78, 0.42), "Verifier:\nWSR + prefix +\nattribution", RED)
arrow(ax, (0.25, 0.49), (0.28, 0.49)); arrow(ax, (0.50, 0.49), (0.53, 0.69))
arrow(ax, (0.50, 0.45), (0.53, 0.29)); arrow(ax, (0.75, 0.69), (0.78, 0.52)); arrow(ax, (0.75, 0.29), (0.78, 0.46))
ax.text(0.5, 0.94, "Sequential watermark verification pipeline", ha="center", fontsize=13, fontweight="bold", color=BLUE)
save(fig, "verification_pipeline.png")

fig, ax = plt.subplots(figsize=(8.0, 4.0))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
box(ax, (0.04, 0.70), "Research problem:\ntrigger activation is\nnot ownership history", BLUE, 0.25, 0.17)
box(ax, (0.37, 0.70), "Training choices:\nreplay / no-replay /\nprototype loss", TEAL, 0.25, 0.17)
box(ax, (0.70, 0.70), "Evaluation contract:\nWSR, exact match,\nprefix, decoys", ORANGE, 0.25, 0.17)
box(ax, (0.20, 0.25), "Evidence:\nclean utility +\nidentity retention", GREEN, 0.25, 0.17)
box(ax, (0.55, 0.25), "Academic insight:\nordered authorization\nprefix recovery", RED, 0.25, 0.17)
arrow(ax, (0.29, 0.70), (0.37, 0.78)); arrow(ax, (0.62, 0.78), (0.70, 0.78))
arrow(ax, (0.82, 0.70), (0.68, 0.40)); arrow(ax, (0.33, 0.70), (0.33, 0.42)); arrow(ax, (0.45, 0.33), (0.55, 0.33))
ax.text(0.5, 0.95, "Overall experimental reasoning", ha="center", fontsize=13, fontweight="bold", color=BLUE)
save(fig, "experimental_reasoning.png")

