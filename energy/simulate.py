"""
Energy of our model's linear layers on a simulated accelerator, with memory traffic included.

The paper's energy model (energy/arithmetic.py) counts arithmetic only. Here SCALE-Sim simulates a
64x64 weight-stationary systolic array running the four linear layers of one Transformer block
(QKV, attention output, MLP up, MLP down) as GEMMs, for M = 1, 8, 64, 256 tokens processed together.
SCALE-Sim's cycles and element counts don't depend on bit-width, so it runs once; each precision
then prices the same counts differently:
- memory: how many elements fit in one 32-bit SRAM/DRAM access (FP16 2, INT8 4, 1-bit weights 32);
- compute: FP16 multiply-accumulate, INT8 multiply-accumulate, or (BitNet) an INT8 add only;
- register file: scaled with the bit-width of the operand.
Leakage (array leakage per PE per cycle) is the same for all three, because the cycles are.

Run: python3 energy/simulate.py          (needs SCALE-Sim, see energy/README.md; takes ~4 min on a CPU)
     python3 energy/simulate.py --reuse  (recompute energy and figures from the last SCALE-Sim run)
Writes results/summary/energy.csv, energy_per_token.png and energy_breakdown.png;
SCALE-Sim's own reports go to results/energy/.
"""

import argparse
import contextlib
import csv
import io
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# Energy per action in pJ: a 40 nm reference model (CACTI/Aladdin-style component models).
# Comparative architecture-level estimates, not silicon measurements.
ENERGY = {
    "mac_int8": 0.845,       # one 8-bit integer multiply-accumulate
    "rf_8bit": 0.009,        # one 8-bit register-file read or write
    "sram_read": 14.734,     # one 32-bit access to a 64 KiB SRAM
    "sram_write": 11.0259,
    "dram": 256.0,           # one 32-bit LPDDR4 transfer, read or write
    "leak_pe_cycle": 0.08,   # array leakage per processing element per cycle (illustrative)
}
# Other arithmetic, scaled from the INT8 MAC by the paper's Table 2 ratios at 45 nm (MUL + ADD energies)
TABLE2_45NM = {"FP16": (1.1, 0.4), "INT8": (0.2, 0.03)}
INT8_MAC_TABLE2 = sum(TABLE2_45NM["INT8"])
COMPUTE = {
    "FP16": ENERGY["mac_int8"] * sum(TABLE2_45NM["FP16"]) / INT8_MAC_TABLE2,  # FP16 multiply-accumulate
    "INT8": ENERGY["mac_int8"],                                                # INT8 multiply-accumulate
    "ADD8": ENERGY["mac_int8"] * TABLE2_45NM["INT8"][1] / INT8_MAC_TABLE2,     # INT8 add (1-bit weight)
}
# name: (weight bits, activation bits, compute per MAC)
PRECISIONS = {"FP16": (16, 16, "FP16"), "W8A8": (8, 8, "INT8"), "BitNet W1A8": (1, 8, "ADD8")}
TOKENS = (1, 8, 64, 256)


def clean(row):
    return {k.strip(): v for k, v in row.items() if k and k.strip()}


def read_report(path):
    with open(path) as f:
        return [clean(r) for r in csv.DictReader(f)]


def actions(elements, bits):
    """32-bit memory actions needed for `elements` values of `bits` bits each."""
    return math.ceil(float(elements) * bits / 32)


def price(compute, access, macs, pes, weight_bits, act_bits, mac_energy):
    """Energy in pJ, by component, for one layer: SCALE-Sim compute and access report rows."""
    rf = (sum(float(access[k]) for k in ("IFMAP Read Count", "IFMAP Write Count", "OFMAP Read Count",
                                         "OFMAP Write Count")) * act_bits / 8
          + sum(float(access[k]) for k in ("Filter Read Count", "Filter Write Count")) * weight_bits / 8)
    sram_reads = actions(access["SRAM IFMAP Reads"], act_bits) + actions(access["SRAM Filter Reads"], weight_bits)
    sram_writes = actions(access["SRAM OFMAP Writes"], act_bits)
    dram = (actions(access["DRAM IFMAP Reads"], act_bits) + actions(access["DRAM Filter Reads"], weight_bits)
            + actions(access["DRAM OFMAP Writes"], act_bits))
    cycles = int(compute["Total Cycles (incl. prefetch)"])
    return {
        "compute": macs * mac_energy,
        "rf": rf * ENERGY["rf_8bit"],
        "sram": sram_reads * ENERGY["sram_read"] + sram_writes * ENERGY["sram_write"],
        "dram": dram * ENERGY["dram"],
        "leakage": pes * cycles * ENERGY["leak_pe_cycle"],
        "cycles": cycles,
    }


def linear_layers(d):
    """(name, K, N) of one block's linear layers: input M x K times weights K x N."""
    return [("qkv", d, 3 * d), ("attn_proj", d, d), ("mlp_fc", d, 4 * d), ("mlp_proj", 4 * d, d)]


def run_scalesim(d, outdir):
    """One SCALE-Sim run over all (M, layer) GEMMs. Returns the run's report folder."""
    from scalesim.scale_sim import scalesim

    os.makedirs(outdir, exist_ok=True)
    topology = os.path.join(outdir, "workload.csv")
    with open(topology, "w") as f:
        f.write("Layer, M, N, K,\n")
        for m in TOKENS:
            for name, k, n in linear_layers(d):
                f.write(f"M{m}_{name}, {m}, {n}, {k},\n")
    layout = os.path.join(outdir, "layout.csv")  # SCALE-Sim requires the file; custom layouts are off
    with open(layout, "w") as f:
        f.write("Layer name,\n")
    with contextlib.redirect_stdout(io.StringIO()):
        sim = scalesim(save_disk_space=True, verbose=False, config=os.path.join(HERE, "accelerator.cfg"),
                       topology=topology, layout=layout, input_type_gemm=True)
        sim.run_scale(top_path=outdir)
    return os.path.join(outdir, "linear_layers")


def plot(rows, outdir):
    import sys
    sys.path.insert(0, os.path.dirname(HERE))
    import matplotlib.pyplot as plt
    from style import COLORS, NAVY

    colors = {"FP16": COLORS["fp"], "W8A8": COLORS["w8a8"], "BitNet W1A8": COLORS["w1a8"]}

    # 1. energy per token vs. tokens processed together
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name in PRECISIONS:
        r = [x for x in rows if x["precision"] == name]
        ax.plot([x["M"] for x in r], [x["dynamic_pJ"] / x["M"] / 1e6 for x in r], "o-", color=colors[name],
                label=f"{name}: compute + memory")
        ax.plot([x["M"] for x in r], [x["compute_pJ"] / x["M"] / 1e6 for x in r], "--", color=colors[name],
                linewidth=1.4, label=f"{name}: arithmetic only (paper's model)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(TOKENS, [str(m) for m in TOKENS])
    ax.set(title="Dynamic energy per token, linear layers (6 blocks)",
           xlabel="Tokens processed together (M)", ylabel="Energy per token (µJ, log scale)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "energy_per_token.png"), dpi=150)
    plt.close(fig)

    # 2. breakdown at the smallest and largest M
    parts = [("compute", "Compute", "#156082"), ("rf", "Register file", "#4EA72E"), ("sram", "SRAM", "#E97132"),
             ("dram", "DRAM", "#0F9ED5"), ("leakage", "Leakage (assumed, same for all)", "#C8CED6")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, m in zip(axes, (TOKENS[0], TOKENS[-1])):
        r = [x for x in rows if x["M"] == m]
        bottom = [0.0] * len(r)
        for key, label, color in parts:
            values = [x[f"{key}_pJ"] / m / 1e6 for x in r]
            ax.bar([x["precision"] for x in r], values, bottom=bottom, color=color, label=label, width=0.6)
            bottom = [b + v for b, v in zip(bottom, values)]
        for i, x in enumerate(r):
            ax.annotate(f'{x["dynamic_pJ"] / m / 1e6:,.1f} µJ dynamic', (i, bottom[i]), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8, color=NAVY)
        ax.set(title=f"M = {m} token{'s' if m > 1 else ''}", ylabel="Energy per token (µJ)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Where the energy goes, linear layers (6 blocks)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "energy_breakdown.png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_embd", type=int, default=384, help="hidden size d (our model: 384)")
    parser.add_argument("--n_layer", type=int, default=6, help="Transformer blocks (our model: 6)")
    parser.add_argument("--rundir", default="results/energy", help="SCALE-Sim reports")
    parser.add_argument("--outdir", default="results/summary")
    parser.add_argument("--reuse", action="store_true", help="reuse existing SCALE-Sim reports in --rundir")
    args = parser.parse_args()

    import configparser
    cfg = configparser.ConfigParser()
    cfg.read(os.path.join(HERE, "accelerator.cfg"))
    pes = cfg.getint("architecture_presets", "ArrayHeight") * cfg.getint("architecture_presets", "ArrayWidth")

    reports = os.path.join(args.rundir, "linear_layers")
    if not (args.reuse and os.path.exists(os.path.join(reports, "COMPUTE_REPORT.csv"))):
        reports = run_scalesim(args.n_embd, args.rundir)
    compute = read_report(os.path.join(reports, "COMPUTE_REPORT.csv"))
    access = read_report(os.path.join(reports, "DETAILED_ACCESS_REPORT.csv"))
    layers = [(m, k, n) for m in TOKENS for _, k, n in linear_layers(args.n_embd)]
    assert len(compute) == len(access) == len(layers)

    rows = []
    for name, (wbits, abits, mac) in PRECISIONS.items():
        for m in TOKENS:
            total = {}
            for i, (mm, k, n) in enumerate(layers):
                if mm != m:
                    continue
                for key, value in price(compute[i], access[i], mm * k * n, pes, wbits, abits, COMPUTE[mac]).items():
                    total[key] = total.get(key, 0) + value * args.n_layer  # identical blocks
            dynamic = total["compute"] + total["rf"] + total["sram"] + total["dram"]
            rows.append(dict(M=m, precision=name, weight_bits=wbits, act_bits=abits, cycles=total["cycles"],
                             macs=sum(m * k * n for mm, k, n in layers if mm == m) * args.n_layer,
                             **{f"{key}_pJ": total[key] for key in ("compute", "rf", "sram", "dram", "leakage")},
                             dynamic_pJ=dynamic, total_pJ=dynamic + total["leakage"]))
    for r in rows:
        fp16 = next(x for x in rows if x["M"] == r["M"] and x["precision"] == "FP16")
        r["dynamic_saving_vs_fp16"] = fp16["dynamic_pJ"] / r["dynamic_pJ"]
        r["total_saving_vs_fp16"] = fp16["total_pJ"] / r["total_pJ"]
        r["compute_saving_vs_fp16"] = fp16["compute_pJ"] / r["compute_pJ"]

    print(f"Linear layers of {args.n_layer} blocks, d = {args.n_embd}; energy per token in µJ")
    print(f"{'M':>4} {'precision':<12} {'compute':>9} {'RF':>7} {'SRAM':>8} {'DRAM':>9} {'dynamic':>9} "
          f"{'leakage':>9}   {'saving vs FP16: arithmetic':>26} {'dynamic':>8} {'total':>6}")
    for r in sorted(rows, key=lambda x: (x["M"], list(PRECISIONS).index(x["precision"]))):
        per = lambda key: r[key] / r["M"] / 1e6
        print(f'{r["M"]:>4} {r["precision"]:<12} {per("compute_pJ"):>9.2f} {per("rf_pJ"):>7.2f} {per("sram_pJ"):>8.2f} '
              f'{per("dram_pJ"):>9.2f} {per("dynamic_pJ"):>9.2f} {per("leakage_pJ"):>9.2f}   '
              f'{r["compute_saving_vs_fp16"]:>25.1f}x {r["dynamic_saving_vs_fp16"]:>7.1f}x {r["total_saving_vs_fp16"]:>5.1f}x')

    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, "energy.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()})
    print(f"saved {path}")
    plot(rows, args.outdir)
    print(f"saved {args.outdir}/energy_per_token.png, energy_breakdown.png")


if __name__ == "__main__":
    main()
