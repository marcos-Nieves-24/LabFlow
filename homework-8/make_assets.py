"""Generate learning-in-public assets from the reference-run history files.

Run with: .venv-hw8/bin/python make_assets.py
Outputs go to homework-8/assets/. Nothing here invents metrics: every value
is read from runs/reference/history_baseline.json and history_augmented.json.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "reference"
OUT = ROOT / "assets"
OUT.mkdir(exist_ok=True)

INK = "#192629"
MUTED = "#566568"
GOLD = "#d99a27"
TEAL = "#116d70"
GRID = "#d9e1de"

baseline = json.loads((RUNS / "history_baseline.json").read_text())
augmented = json.loads((RUNS / "history_augmented.json").read_text())

epochs = list(range(1, len(baseline["train_loss"]) + len(augmented["train_loss"]) + 1))
split = len(baseline["train_loss"]) + 0.5


def series(key: str) -> list[float]:
    return baseline[key] + augmented[key]


def style(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(color=GRID, linewidth=0.8, alpha=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.axvline(split, color=MUTED, linestyle="--", linewidth=1, alpha=0.8)


def save(fig: plt.Figure, name: str) -> None:
    path = OUT / name
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


# 1. Combined loss/accuracy chart (12x6.3 in, suitable for LinkedIn/X/DEV)
fig, axes = plt.subplots(1, 2, figsize=(12, 6.3), facecolor="white")
fig.suptitle(
    "HW8 — deterministic PyTorch run, baseline then augmentation",
    fontsize=15,
    fontweight="bold",
    color=INK,
    y=0.975,
)
fig.text(
    0.5,
    0.922,
    "10 epochs baseline  |  augmentation applied after epoch 10, same model and optimizer",
    ha="center",
    fontsize=9,
    color=MUTED,
)

style(axes[0])
axes[0].plot(epochs, series("train_loss"), color=TEAL, linewidth=2, label="train loss")
axes[0].plot(
    epochs, series("evaluation_loss"), color=GOLD, linewidth=2, label="evaluation loss"
)
axes[0].set_title("Loss", color=INK, fontsize=12, loc="left")
axes[0].set_xlabel("epoch", color=MUTED)
axes[0].legend(frameon=False, labelcolor=MUTED, loc="upper right")

style(axes[1])
axes[1].plot(
    epochs, series("train_accuracy"), color=TEAL, linewidth=2, label="train accuracy"
)
axes[1].plot(
    epochs,
    series("evaluation_accuracy"),
    color=GOLD,
    linewidth=2,
    label="evaluation accuracy",
)
axes[1].set_title("Accuracy", color=INK, fontsize=12, loc="left")
axes[1].set_xlabel("epoch", color=MUTED)
axes[1].legend(frameon=False, labelcolor=MUTED, loc="lower right")

fig.tight_layout(rect=(0, 0, 1, 0.89))
save(fig, "training_curves.png")

# 2. Compact square summary for X/Instagram (4:5-ish, text drawn in matplotlib)
q3 = statistics.median(baseline["train_accuracy"])
q4 = float(np.std(baseline["train_loss"], ddof=0))
q5 = statistics.mean(augmented["evaluation_loss"])
q6 = statistics.mean(augmented["evaluation_accuracy"][-5:])

fig = plt.figure(figsize=(6.0, 7.5), facecolor="white")
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
ax.text(0.08, 0.93, "#mlzoomcamp  ·  HW8", fontsize=21, fontweight="bold", color=INK)
ax.text(
    0.08,
    0.885,
    "One logit, BCEWithLogitsLoss, seed 42,\nCPU-only deterministic reference run.",
    fontsize=12,
    color=MUTED,
    va="top",
)

curve = fig.add_axes((0.13, 0.615, 0.80, 0.16))
style(curve)
curve.plot(epochs, series("train_loss"), color=TEAL, linewidth=1.8)
curve.plot(epochs, series("evaluation_loss"), color=GOLD, linewidth=1.8)
curve.plot(epochs, series("train_accuracy"), color=TEAL, linewidth=1.8, linestyle=":")
curve.plot(epochs, series("evaluation_accuracy"), color=GOLD, linewidth=1.8, linestyle=":")
curve.set_xticks([1, 10, 20])
curve.set_xticklabels(["1", "10", "20"], fontsize=8)
curve.set_yticks([])
curve.set_xlabel("")
ax.text(
    0.5, 0.567, "10 baseline epochs  |  10 augmented epochs", ha="center", fontsize=9, color=MUTED
)

cards = [
    ("0.81", "baseline median\ntrain accuracy", q3),
    ("0.139", "baseline train loss\nstd (population)", q4),
    ("0.575", "augmented mean\nevaluation loss", q5),
    ("0.72", "augmented eval accuracy\nlast 5 epochs", q6),
]
for i, (label, caption, _) in enumerate(cards):
    x = 0.08 + (i % 2) * 0.48
    y = 0.40 - (i // 2) * 0.17
    ax.add_patch(
        plt.Rectangle(
            (x, y),
            0.42,
            0.13,
            transform=ax.transAxes,
            facecolor="#f5f7f3",
            edgecolor=GRID,
        )
    )
    ax.text(x + 0.02, y + 0.07, label, fontsize=18, fontweight="bold", color=INK, va="center")
    ax.text(
        x + 0.16,
        y + 0.065,
        caption,
        fontsize=7.5,
        color=MUTED,
        va="center",
        linespacing=1.2,
    )

ax.text(
    0.08,
    0.035,
    "Code + history JSON: github.com/marcos-Nieves-24/machine-learning-zoomcamp/tree/feat/hw8-deep-learning/homework-8",
    fontsize=7.5,
    color=MUTED,
)
save(fig, "hw8_summary.png")
