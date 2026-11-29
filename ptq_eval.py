"""
Post-training quantization (PTQ) vs. quantization-aware training (QAT), as in the BitNet paper's Table 3.

PTQ rows take the trained FP model and quantize its block linear layers afterwards, with no retraining
(BitLinear without SubLN, since the FP model was trained without it). QAT rows are the models trained
with quantized weights from the start. Every row is evaluated the same way: on the full validation set,
split into non-overlapping windows of block_size characters, so every character is counted once.

Run: python3 ptq_eval.py               (or ./run.sh ptq)
     python3 ptq_eval.py --rows 1      (only the FP row, e.g. to time one evaluation; prints, saves nothing)
A full run writes results/summary/ptq.csv and results/summary/ptq.png.
"""

import argparse
import csv
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import GPT, GPTConfig, BitLinear

# label, weights, activations, method, checkpoint run, PTQ bits (weight_bits, act_bits) or None
ROWS = [
    ("FP (bf16)",     "16", "16", "-",   "fp",   None),
    ("W8A8 PTQ",      "8",  "8",  "PTQ", "fp",   (8, 8)),
    ("W4A8 PTQ",      "4",  "8",  "PTQ", "fp",   (4, 8)),
    ("W1A8 PTQ",      "1",  "8",  "PTQ", "fp",   (1, 8)),
    ("W1A16 PTQ",     "1",  "16", "PTQ", "fp",   (1, None)),
    ("W8A8 QAT",      "8",  "8",  "QAT", "w8a8", None),
    ("BitNet W1A8 QAT", "1", "8", "QAT", "w1a8", None),
]

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="results", help="folder with the trained runs <results>/<fp|w8a8|w1a8>/ckpt.pt")
parser.add_argument("--outdir", default="results/summary")
parser.add_argument("--rows", default="", help="comma-separated row numbers (1-based) to evaluate, default all")
parser.add_argument("--batch_size", type=int, default=32, help="windows per forward pass")
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()


def load_model(run):
    """GPT from <results>/<run>/ckpt.pt, on the CPU, plus the training step and config it was saved with."""
    ckpt = torch.load(os.path.join(args.results, run, "ckpt.pt"), map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ckpt["model_args"]))
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
    return model, ckpt["iter_num"], ckpt["config"]


def quantize_after_training(model, weight_bits, act_bits):
    """Replace every nn.Linear inside the Transformer blocks by a BitLinear with the same weights (no SubLN)."""
    assert model.config.quant == "fp", "PTQ starts from the FP model"
    for block in model.transformer.h:
        for parent in (block.attn, block.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    q = BitLinear(child.in_features, child.out_features, bias=child.bias is not None,
                                  weight_bits=weight_bits, act_bits=act_bits, sub_ln=False)
                    q.load_state_dict(child.state_dict())
                    setattr(parent, name, q)


@torch.no_grad()
def evaluate(model, data, block_size):
    """Mean next-character cross-entropy and accuracy over all non-overlapping windows of the data."""
    n = (len(data) - 1) // block_size
    x_all = torch.from_numpy(data[:n * block_size].astype(np.int64)).view(n, block_size)
    y_all = torch.from_numpy(data[1:n * block_size + 1].astype(np.int64)).view(n, block_size)
    nll, correct = 0.0, 0
    for i in range(0, n, args.batch_size):
        x, y = x_all[i:i + args.batch_size].to(args.device), y_all[i:i + args.batch_size].to(args.device)
        with torch.autocast(device_type=args.device.split(":")[0], dtype=torch.bfloat16):  # as in training
            logits, _ = model(x, y)
        logits = logits.float()
        nll += F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum").item()
        correct += (logits.argmax(-1) == y).sum().item()
    tokens = n * block_size
    return nll / tokens, correct / tokens, tokens


def plot(results, path):
    import matplotlib.pyplot as plt
    from style import COLORS, readable_log_y

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = [COLORS["fp"] if r["method"] == "-" else COLORS["ptq"] if r["method"] == "PTQ"
              else COLORS[r["run"]] for r in results]
    labels = [r["model"].replace(" PTQ", "\nPTQ").replace(" QAT", "\nQAT") for r in results]
    bars = ax.bar(labels, [r["val_ppl"] for r in results], color=colors, width=0.65)
    for bar, r in zip(bars, results):
        ax.annotate(f'{r["val_ppl"]:.2f}', (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    vocab = results[0]["vocab_size"]
    ax.axhline(vocab, color=COLORS["w1a8"], linewidth=1, linestyle="--")
    ax.annotate(f"random guessing ({vocab} characters)", (len(results) - 0.5, vocab),
                xytext=(0, 4), textcoords="offset points", ha="right", va="bottom", fontsize=9)
    readable_log_y(ax)
    ax.set_ylim(top=max(vocab, max(r["val_ppl"] for r in results)) * 2.5)
    ax.set(title="Quantizing after training (PTQ) vs. training with quantized weights (QAT)",
           ylabel="Validation perplexity (log scale)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


rows = [ROWS[int(i) - 1] for i in args.rows.split(",")] if args.rows else ROWS
results = []
for label, wbits, abits, method, run, ptq_bits in rows:
    start = time.time()
    model, step, config = load_model(run)
    if ptq_bits:
        quantize_after_training(model, *ptq_bits)
    model.to(args.device).eval()
    data = np.memmap(os.path.join("data", config["dataset"], "val.bin"), dtype=np.uint16, mode="r")
    loss, acc, tokens = evaluate(model, data, model.config.block_size)
    seconds = time.time() - start
    results.append(dict(model=label, weights=wbits, activations=abits, method=method, run=run, step=step,
                        val_loss=loss, val_ppl=math.exp(loss), val_acc=acc, tokens=tokens,
                        vocab_size=model.config.vocab_size, seconds=seconds))
    print(f"{label:<17} loss {loss:.4f}  ppl {math.exp(loss):8.2f}  acc {acc:.4f}"
          f"  ({run} checkpoint, step {step}, {tokens:,} characters, {seconds:.1f} s)")
    del model
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

if args.rows:
    raise SystemExit("subset of rows: nothing saved")
os.makedirs(args.outdir, exist_ok=True)
fields = ["model", "weights", "activations", "method", "run", "step", "val_loss", "val_ppl", "val_acc", "tokens"]
csv_path = os.path.join(args.outdir, "ptq.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for r in results:
        writer.writerow({**r, "val_loss": f'{r["val_loss"]:.4f}', "val_ppl": f'{r["val_ppl"]:.3f}',
                         "val_acc": f'{r["val_acc"]:.4f}'})
print(f"saved {csv_path}")
plot(results, os.path.join(args.outdir, "ptq.png"))
print(f"saved {os.path.join(args.outdir, 'ptq.png')}")
