"""
Figures for the fp / w8a8 / w1a8 (BitNet) comparison, from each run's metrics.csv, steps.csv and ckpt.pt.
Run: python3 plot.py                                   (reads results/fp/, results/w8a8/, results/w1a8/, writes results/plots/)
     python3 plot.py --prefix results-smoke/ --outdir results-smoke/plots
Figures whose data is missing are skipped, so this also works while training is still running.
"""

import argparse
import csv
import glob
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# style "C": soft gray card, deck colors (Office theme of the seminar slides), Lato font
NAVY = "#0E2841"
for font_file in glob.glob("/usr/share/fonts/truetype/lato/Lato-*.ttf"):
    font_manager.fontManager.addfont(font_file)
plt.rcParams.update({
    "font.family": "Lato", "figure.facecolor": "white", "axes.facecolor": "#F2F2F2",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
    "axes.grid": True, "grid.color": "white", "grid.linewidth": 1.5, "axes.axisbelow": True,
    "text.color": NAVY, "axes.labelcolor": NAVY, "axes.titlecolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0, "legend.frameon": False, "lines.linewidth": 2.2,
})

RUNS = [
    ("fp", "FP baseline (bf16)", "#156082"),
    ("w8a8", "W8A8 (8-bit weights)", "#4EA72E"),
    ("w1a8", "BitNet W1A8 (1-bit weights)", "#E97132"),
]
HIST_LAYER = "transformer.h.0.mlp.c_fc.weight"

parser = argparse.ArgumentParser()
parser.add_argument("--prefix", default="results/", help="run folders are <prefix>fp, <prefix>w8a8, <prefix>w1a8")
parser.add_argument("--outdir", default="results/plots")
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def column(rows, key):
    """(steps, values) for rows where `key` exists and is non-empty."""
    pairs = [(int(r["step"]), float(r[key])) for r in rows if r.get(key) not in (None, "")]
    return [p[0] for p in pairs], [p[1] for p in pairs]


runs = []
for quant, label, color in RUNS:
    run_dir = f"{args.prefix}{quant}"
    metrics = read_csv(os.path.join(run_dir, "metrics.csv"))
    if not metrics:
        print(f"skipping {quant}: no metrics in {run_dir}/")
        continue
    runs.append(dict(quant=quant, label=label, color=color, dir=run_dir, metrics=metrics,
                     steps=read_csv(os.path.join(run_dir, "steps.csv"))))
if not runs:
    raise SystemExit("no runs found")


def save(fig, name):
    path = os.path.join(args.outdir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


def line_plot(ax, rows_key, key, **kwargs):
    for run in runs:
        x, y = column(run[rows_key], key)
        if x:
            ax.plot(x, y, label=run["label"], color=run["color"], **kwargs)


def has(rows_key, key):
    return any(column(run[rows_key], key)[0] for run in runs)


def readable_log_y(ax):
    # log scale with plain-number tick labels at 1, 2, 5 x 10^k
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


# 1. loss (main result)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, key, title in zip(axes, ("train_loss", "val_loss"), ("Training loss", "Validation loss")):
    line_plot(ax, "metrics", key)
    ax.set_title(title)
    ax.set_xlabel("Training step")
axes[0].set_ylabel("Cross-entropy loss (next character)")
axes[1].legend()
fig.suptitle("Full precision vs. 8-bit vs. 1-bit (BitNet) linear layers")
save(fig, "loss.png")

# 2. validation perplexity
if has("metrics", "val_ppl"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    line_plot(ax, "metrics", "val_ppl")
    readable_log_y(ax)
    ax.set(title="Validation perplexity", xlabel="Training step", ylabel="Perplexity (log scale)")
    ax.legend()
    save(fig, "perplexity.png")

# 3. next-character accuracy
if has("metrics", "val_acc"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, key, title in zip(axes, ("train_acc", "val_acc"), ("Training accuracy", "Validation accuracy")):
        line_plot(ax, "metrics", key)
        ax.set_title(title)
        ax.set_xlabel("Training step")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_ylabel("Next-character accuracy (top-1)")
    axes[1].legend()
    save(fig, "accuracy.png")

# 4. validation loss vs. wall-clock time
if has("metrics", "elapsed_s"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for run in runs:
        _, minutes = column(run["metrics"], "elapsed_s")
        _, val = column(run["metrics"], "val_loss")
        ax.plot([m / 60 for m in minutes], val, label=run["label"], color=run["color"])
    ax.set(title="Validation loss vs. training time (simulated quantization, plain PyTorch)",
           xlabel="Wall-clock time (minutes)", ylabel="Validation loss")
    ax.legend()
    save(fig, "loss_vs_time.png")

# 5. sign-flip rate with the learning rate on a second axis
if has("metrics", "flip_rate"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    line_plot(ax, "metrics", "flip_rate")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set(title="Sign flips of (W - mean W) between evaluations", xlabel="Training step",
           ylabel="Weights whose 1-bit sign changed")
    handles, labels = ax.get_legend_handles_labels()
    lr_x, lr_y = column(runs[0]["metrics"], "lr")
    if lr_x:
        ax_lr = ax.twinx()
        lr_line, = ax_lr.plot(lr_x, lr_y, color="gray", linestyle="--")
        ax_lr.set_ylabel("Learning rate", color="gray")
        ax_lr.grid(False)
        handles, labels = handles + [lr_line], labels + ["learning rate (right axis)"]
    ax.legend(handles, labels, loc="upper right")
    save(fig, "flip_rate.png")

# 6. gradient norm (pre-clipping), mean per log interval with the max as a faint line
if has("steps", "grad_norm_mean"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for run in runs:
        x, mean = column(run["steps"], "grad_norm_mean")
        _, peak = column(run["steps"], "grad_norm_max")
        ax.plot(x, mean, label=run["label"], color=run["color"])
        if peak:
            ax.plot(x, peak, color=run["color"], alpha=0.25, linewidth=0.8)
    readable_log_y(ax)
    ax.set(title="Gradient norm before clipping (line: mean, faint: max)", xlabel="Training step",
           ylabel="Global gradient L2 norm (log scale)")
    ax.legend()
    save(fig, "grad_norm.png")

# 7. weight histograms of one layer from the saved checkpoints
ckpts = {run["quant"]: os.path.join(run["dir"], "ckpt.pt") for run in runs
         if os.path.exists(os.path.join(run["dir"], "ckpt.pt"))}
if ckpts:
    import torch

    def load_weight(path):
        # mmap: only the one plotted layer is read from disk, not the whole checkpoint with optimizer state
        ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
        return state[HIST_LAYER].float(), ckpt["iter_num"]

    panels = []
    if "fp" in ckpts:
        w, step = load_weight(ckpts["fp"])
        panels.append(("FP weights", w, "#156082", step))
    if "w8a8" in ckpts:
        w, step = load_weight(ckpts["w8a8"])
        scale = w.abs().max() / 127
        panels.append(("W8A8 8-bit weights", (w / scale).round().clamp(-127, 127) * scale, "#4EA72E", step))
    if "w1a8" in ckpts:
        w, step = load_weight(ckpts["w1a8"])
        panels.append(("BitNet latent weights", w, "#E97132", step))
        beta = w.abs().mean()
        panels.append(("BitNet 1-bit weights (+/- beta)",
                       ((w - w.mean() > 0).float() * 2 - 1) * beta, "#E97132", step))
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.8))
    axes = [axes] if len(panels) == 1 else axes
    for ax, (title, w, color, step) in zip(axes, panels):
        values = w.flatten()
        if title.startswith("BitNet 1-bit"):
            plus = (values > 0).float().mean().item()
            ax.bar([-1, 1], [1 - plus, plus], color=color, width=0.5)
            ax.set_xticks([-1, 1], [f"-beta\n({-values.abs().max().item():.3f})",
                                    f"+beta\n({values.abs().max().item():.3f})"])
            ax.set_ylabel("Fraction of weights")
        else:
            ax.hist(values.numpy(), bins=100, color=color, alpha=0.8)
            ax.set_ylabel("Count")
        ax.set_title(f"{title}\n(checkpoint at step {step})", fontsize=10)
    fig.suptitle(f"Weight distribution of {HIST_LAYER}")
    save(fig, "weight_histograms.png")

# 8. summary table
rows = []
for run in runs:
    m = run["metrics"]
    _, val = column(m, "val_loss")
    _, acc = column(m, "val_acc")
    _, elapsed = column(m, "elapsed_s")
    rows.append(dict(model=run["label"], last_step=m[-1]["step"], val_loss=f"{val[-1]:.4f}",
                     val_ppl=f"{math.exp(val[-1]):.2f}", best_val_loss=f"{min(val):.4f}",
                     val_acc=f"{acc[-1]:.4f}" if acc else "", train_minutes=f"{elapsed[-1] / 60:.1f}" if elapsed else ""))
summary_path = os.path.join(args.outdir, "summary.csv")
with open(summary_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"saved {summary_path}\n")
print(f"{'model':<30} {'step':>6} {'val loss':>9} {'val ppl':>8} {'best val':>9} {'val acc':>8} {'minutes':>8}")
for r in rows:
    print(f"{r['model']:<30} {r['last_step']:>6} {r['val_loss']:>9} {r['val_ppl']:>8} {r['best_val_loss']:>9} "
          f"{r['val_acc']:>8} {r['train_minutes']:>8}")
