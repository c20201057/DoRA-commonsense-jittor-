#!/usr/bin/env python3
"""
Enhanced loss curve for PPT presentation.
Train/Eval loss + LR curve + Epoch boundaries + Best model annotation.
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import matplotlib.patheffects as pe

# ── Data Loading ──────────────────────────────────────────────
csv_path = os.path.join(os.path.dirname(__file__),
    "finetuned_result", "dora_r32_jittor", "loss_metrics.csv")
out_path = os.path.join(os.path.dirname(__file__),
    "finetuned_result", "dora_r32_jittor", "loss_curve_ppt.png")

train_steps, train_losses, train_lrs = [], [], []
eval_steps, eval_losses = [], []
epoch_boundaries = {}  # epoch -> first step

with open(csv_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    prev_epoch = None
    for row in reader:
        step = int(float(row["step"]))
        epoch = int(row["epoch"])
        split = row["split"].strip().lower()
        loss = float(row["loss"])
        lr = float(row["lr"]) if row.get("lr") else None

        if epoch != prev_epoch:
            epoch_boundaries[epoch] = step
            prev_epoch = epoch

        if split == "train":
            train_steps.append(step)
            train_losses.append(loss)
            if lr is not None:
                train_lrs.append((step, lr))
        elif split == "eval":
            eval_steps.append(step)
            eval_losses.append(loss)

train_steps = np.array(train_steps)
train_losses = np.array(train_losses)
eval_steps = np.array(eval_steps)
eval_losses = np.array(eval_losses)
lr_steps = np.array([x[0] for x in train_lrs])
lr_vals = np.array([x[1] for x in train_lrs])

# ── Smoothing ─────────────────────────────────────────────────
def moving_average(y, window=51):
    if window <= 1 or y.size < window:
        return y.copy()
    pad_l = window // 2
    pad_r = window - 1 - pad_l
    y_pad = np.pad(y, (pad_l, pad_r), mode="edge")
    kernel = np.ones(window) / float(window)
    return np.convolve(y_pad, kernel, mode="valid")

train_smooth = moving_average(train_losses, 51)

# ── Best model ────────────────────────────────────────────────
best_idx = int(np.argmin(eval_losses))
best_step = int(eval_steps[best_idx])
best_loss = float(eval_losses[best_idx])

# ── Plot Setup ────────────────────────────────────────────────
# PPT-friendly: larger fonts, clean, coordinated with blue theme
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFC",
    "axes.edgecolor": "#CCCCCC",
    "grid.color": "#E0E0E0",
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
})

fig, ax1 = plt.subplots(figsize=(13, 5.5), dpi=200)
ax2 = ax1.twinx()  # right axis for LR

# ── Color Palette (coordinated with PPT midblue theme) ───────
C_TRAIN_RAW   = "#A8C8E8"  # light blue
C_TRAIN_SMOOTH = "#1B5E8A" # deep blue
C_EVAL        = "#FF8C00"  # dark orange
C_LR          = "#2CA02C"  # green
C_BEST        = "#E03030"  # red
C_EPOCH       = "#888888"  # gray

# ── Epoch Boundaries (lines only, labels drawn after ylim is set) ──
for ep, s in epoch_boundaries.items():
    if ep > 1:
        ax1.axvline(x=s, color=C_EPOCH, linestyle=":", linewidth=1.2, alpha=0.7, zorder=1)

# ── Train Loss (raw + smooth) ────────────────────────────────
ax1.plot(train_steps, train_losses,
         color=C_TRAIN_RAW, alpha=0.18, linewidth=0.8, zorder=2)
ax1.plot(train_steps, train_smooth,
         color=C_TRAIN_SMOOTH, alpha=0.95, linewidth=2.5, zorder=3,
         label="Train Loss (smoothed)")

# ── Eval Loss ─────────────────────────────────────────────────
ax1.plot(eval_steps, eval_losses,
         color=C_EVAL, marker="o", markersize=3.5, linewidth=1.8, alpha=0.9,
         zorder=4, label="Eval Loss")

# ── Best Model Point ──────────────────────────────────────────
ax1.scatter([best_step], [best_loss], s=200, color=C_BEST,
            edgecolors="white", linewidths=2, zorder=6, marker="*")
ax1.annotate(
    f"Best: step {best_step:,}\nloss = {best_loss:.4f}",
    xy=(best_step, best_loss),
    xytext=(-80, 50), textcoords="offset points",
    fontsize=10, fontweight="bold", color=C_BEST,
    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C_BEST, alpha=0.92, lw=1.5),
    arrowprops=dict(arrowstyle="-|>", color=C_BEST, lw=1.5,
                    connectionstyle="arc3,rad=0.2"),
    zorder=7,
)

# ── Learning Rate (right axis) ────────────────────────────────
ax2.plot(lr_steps, lr_vals, color=C_LR, linewidth=1.5, alpha=0.7,
         linestyle="--", zorder=2, label="Learning Rate")
ax2.set_ylabel("Learning Rate", fontsize=12, color=C_LR, labelpad=10)
ax2.tick_params(axis="y", colors=C_LR, labelsize=10)
ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0e}"))
ax2.spines["right"].set_color(C_LR)
ax2.spines["right"].set_alpha(0.5)

# ── Axis Formatting ──────────────────────────────────────────
y_low = max(0, float(np.min(eval_losses)) - 0.05)
y_high = float(np.percentile(train_losses, 99.5)) * 1.08
y_high = max(y_high, float(np.max(eval_losses)) * 1.08)
ax1.set_ylim(y_low, y_high)
ax1.set_xlim(0, int(train_steps[-1]))

ax1.set_xlabel("Training Step", fontsize=12, labelpad=8)
ax1.set_ylabel("Loss", fontsize=12, labelpad=8)
ax1.set_title("DoRA Jittor 训练过程: Loss & Learning Rate",
              fontsize=15, fontweight="bold", pad=14)

ax1.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
ax1.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
ax1.tick_params(axis="both", labelsize=10)
ax1.grid(True, zorder=0)

# ── Re-draw epoch labels after ylim is set ────────────────────
for ep, s in epoch_boundaries.items():
    if ep > 1:
        ax1.text(s + 150, y_high * 0.97, f"Epoch {ep}",
                 fontsize=10, color=C_EPOCH, va="top", ha="left",
                 fontweight="bold", alpha=0.85,
                 path_effects=[pe.withStroke(linewidth=3, foreground="white")])

# ── Warmup / Cosine Decay phase annotation ────────────────────
warmup_end = 100  # 100 steps warmup
ax1.axvspan(0, warmup_end, alpha=0.06, color="#FFD700", zorder=0)
ax1.text(warmup_end / 2, y_high * 0.92, "Warmup",
         fontsize=9, ha="center", color="#B8860B", alpha=0.9,
         fontweight="bold",
         path_effects=[pe.withStroke(linewidth=2, foreground="white")])

# ── Combined Legend ───────────────────────────────────────────
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
from matplotlib.lines import Line2D
best_handle = Line2D([0], [0], marker="*", color="w", markerfacecolor=C_BEST,
                     markersize=14, markeredgecolor="white", markeredgewidth=1.5,
                     label=f"Best Model (step {best_step:,})")
all_handles = lines1 + lines2 + [best_handle]
all_labels = labels1 + labels2 + [best_handle.get_label()]
ax1.legend(all_handles, all_labels,
           loc="upper right", fontsize=10, framealpha=0.95,
           edgecolor="#CCCCCC", fancybox=True, shadow=False)

# ── Save ──────────────────────────────────────────────────────
plt.tight_layout()
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
print(f"Saved: {out_path}")
