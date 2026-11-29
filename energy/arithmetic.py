"""
Arithmetic-only energy of BitNet vs. a full-precision Transformer, as in the BitNet paper (Section 2.3, Eq. 16-18).

1. Reproduces the paper's Table 1 (6.7B, 13B, 30B models, input length 512) to pin down how it counts.
2. Applies the same counting to our three trained models (input length 256): FP16, W8A8 and BitNet W1A8,
   with attention in FP16 for all three, as in training (only the block linear layers are quantized).

Counting, inferred from Table 1 (the paper does not spell it out; this reproduces its numbers):
- the linear layers of every block: QKV (d -> 3d), attention output (d -> d), MLP (d -> 4d -> d);
- plus the attention score matmuls Q K^T and A V over the full input length;
- embeddings and the LM head are not counted.
- Transformer: every matmul in FP32 or FP16, one MUL and one ADD per multiply-accumulate (Eq. 16-17).
- BitNet: linear layers need only INT8 additions plus the rescaling multiplications of Eq. 18;
  the attention matmuls stay in FP16 (BitNet keeps them in high precision).

Run: python3 energy/arithmetic.py      (writes results/summary/energy_arithmetic.csv)
"""

import csv
import os

# Energy per operation in pJ (paper Table 2, from Horowitz 2014 and Zhang et al. 2022)
E_ADD = {"45nm": {"FP32": 0.9, "FP16": 0.4, "INT8": 0.03}, "7nm": {"FP32": 0.38, "FP16": 0.16, "INT8": 0.007}}
E_MUL = {"45nm": {"FP32": 3.7, "FP16": 1.1, "INT8": 0.2}, "7nm": {"FP32": 1.31, "FP16": 0.34, "INT8": 0.07}}

# Paper Table 1: energy in J, (model, weight bits) -> {node: (MUL, ADD)}
PAPER_TABLE_1 = {
    ("6.7B", 32): {"7nm": (4.41, 1.28), "45nm": (12.46, 3.03)},
    ("6.7B", 16): {"7nm": (1.14, 0.54), "45nm": (3.70, 1.35)},
    ("6.7B", 1):  {"7nm": (0.02, 0.04), "45nm": (0.08, 0.13)},
    ("13B", 32):  {"7nm": (8.58, 2.49), "45nm": (24.23, 5.89)},
    ("13B", 16):  {"7nm": (2.23, 1.05), "45nm": (7.20, 2.62)},
    ("13B", 1):   {"7nm": (0.04, 0.06), "45nm": (0.12, 0.24)},
    ("30B", 32):  {"7nm": (20.09, 5.83), "45nm": (56.73, 13.80)},
    ("30B", 16):  {"7nm": (5.21, 2.45), "45nm": (16.87, 6.13)},
    ("30B", 1):   {"7nm": (0.06, 0.14), "45nm": (0.20, 0.53)},
}

# name: (hidden size d, layers, input length); paper Table 5, and our nanoGPT config
MODELS = {"6.7B": (4096, 32, 512), "13B": (5120, 40, 512), "30B": (7168, 48, 512), "ours (10.65M)": (384, 6, 256)}


def gemms(d, layers, length):
    """(m, n, p) of every matmul: an m x n input times an n x p matrix. Returns (linear layers, attention)."""
    per_block = [(length, d, 3 * d), (length, d, d), (length, d, 4 * d), (length, 4 * d, d)]
    attention = [(length, d, length), (length, length, d)]  # Q K^T and A V, all heads together
    return per_block * layers, attention * layers


def energy(d, layers, length, linear_fmt, attention_fmt, node):
    """{"linear": (MUL J, ADD J), "attention": (MUL J, ADD J)} for one forward pass over `length` tokens.
    Formats: "FP32", "FP16", "INT8" (full multiply-accumulate) or "1bit" (BitNet linear layer)."""
    linear, attention = gemms(d, layers, length)
    parts = {}
    for part, shapes, fmt in (("linear", linear, linear_fmt), ("attention", attention, attention_fmt)):
        adds = sum(m * (n - 1) * p for m, n, p in shapes)  # Eq. 16
        if fmt == "1bit":
            muls = sum(m * p + m * n for m, n, p in shapes)  # Eq. 18: only the rescaling by beta and gamma/Qb
            parts[part] = (muls * E_MUL[node]["INT8"] * 1e-12, adds * E_ADD[node]["INT8"] * 1e-12)
        else:
            muls = sum(m * n * p for m, n, p in shapes)  # Eq. 17
            parts[part] = (muls * E_MUL[node][fmt] * 1e-12, adds * E_ADD[node][fmt] * 1e-12)
    return parts


# weight bits in Table 1 -> (linear format, attention format); BitNet keeps attention in FP16
PAPER_FORMATS = {32: ("FP32", "FP32"), 16: ("FP16", "FP16"), 1: ("1bit", "FP16")}
# our three trained models: only the block linear layers are quantized, attention stays bf16 (~FP16)
OUR_FORMATS = {"FP16": ("FP16", "FP16"), "W8A8": ("INT8", "FP16"), "BitNet W1A8": ("1bit", "FP16")}

rows = []
print("Paper Table 1 vs. this counting (energy in J, input length 512)")
print(f"{'model':<6} {'bits':>4} {'node':>5}   {'MUL paper':>9} {'ours':>8}   {'ADD paper':>9} {'ours':>8}")
for (name, bits), nodes in PAPER_TABLE_1.items():
    for node, (paper_mul, paper_add) in nodes.items():
        parts = energy(*MODELS[name], *PAPER_FORMATS[bits], node)
        mul, add = parts["linear"][0] + parts["attention"][0], parts["linear"][1] + parts["attention"][1]
        print(f"{name:<6} {bits:>4} {node:>5}   {paper_mul:>9.2f} {mul:>8.3f}   {paper_add:>9.2f} {add:>8.3f}")
        rows.append(dict(model=name, variant=f"W{bits}", node=node, paper_mul_J=paper_mul, mul_J=f"{mul:.4g}",
                         paper_add_J=paper_add, add_J=f"{add:.4g}"))

d, layers, length = MODELS["ours (10.65M)"]
for node in ("7nm", "45nm"):
    print(f"\nOur model, same counting (input length {length}), {node}, energy in uJ")
    print(f"{'':<12} {'linear layers':>14} {'attention':>10} {'total':>9}   {'linear share':>12}")
    for label, fmts in OUR_FORMATS.items():
        parts = energy(d, layers, length, *fmts, node)
        lin, att = sum(parts["linear"]) * 1e6, sum(parts["attention"]) * 1e6
        print(f"{label:<12} {lin:>14.2f} {att:>10.2f} {lin + att:>9.2f}   {lin / (lin + att):>11.0%}")
        rows.append(dict(model="ours (10.65M)", variant=label, node=node,
                         mul_J=f'{parts["linear"][0] + parts["attention"][0]:.4g}',
                         add_J=f'{parts["linear"][1] + parts["attention"][1]:.4g}',
                         linear_J=f"{lin * 1e-6:.4g}", attention_J=f"{att * 1e-6:.4g}"))

fields = ["model", "variant", "node", "paper_mul_J", "mul_J", "paper_add_J", "add_J", "linear_J", "attention_J"]
os.makedirs("results/summary", exist_ok=True)
with open("results/summary/energy_arithmetic.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print("saved results/summary/energy_arithmetic.csv")
