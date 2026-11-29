# Energy estimates

How much inference energy do 1-bit weights save? Two estimates, both analytical (nothing here is measured on hardware):

| Script | Counts | Output (in `results/summary/`) |
|---|---|---|
| `arithmetic.py` | multiplications and additions only, as in the BitNet paper (Eq. 16–18) | `energy_arithmetic.csv` |
| `simulate.py` | arithmetic **plus** register-file, SRAM and DRAM traffic on a simulated accelerator | `energy.csv`, `energy_per_token.png`, `energy_breakdown.png` |

## Setup and usage

```bash
python3 energy/arithmetic.py        # no extra dependencies, instant

# simulate.py needs SCALE-Sim v3 (tested at this commit)
pip install "git+https://github.com/scalesim-project/scale-sim-v3.git@f79d7bc39a80a21fc35bc667967b76a15b311f49"
python3 energy/simulate.py          # ~4 min on a CPU
python3 energy/simulate.py --reuse  # recompute from the last SCALE-Sim run
python3 energy/simulate.py --n_embd 768 --n_layer 12   # other model shapes, e.g. GPT-2 small
```

## `arithmetic.py`

Reproduces the paper's Table 1 (6.7B, 13B, 30B) with the paper's per-operation energies (Table 2), then applies
the same counting to our models. The paper doesn't state what it counts; this counting reproduces its table:
the block linear layers plus the attention matmuls (QKᵀ, AV), with the attention matmuls kept in FP16 for BitNet.

## `simulate.py`

- **Workload:** the four linear layers of one block (QKV, attention output, MLP up, MLP down) as GEMMs,
  times the number of blocks, for M = 1, 8, 64, 256 tokens processed together (M = 1 is generating one token
  for one user; larger M is batched generation or prompt processing).
- **Hardware** (`accelerator.cfg`): 64×64 weight-stationary systolic array, 64 KiB SRAM per operand, 1 GHz.
- **Energy per action:** a 40 nm reference model (CACTI/Aladdin-style component models): INT8 multiply-accumulate
  0.845 pJ, 8-bit register access 0.009 pJ, 32-bit SRAM read/write 14.73/11.03 pJ, 32-bit DRAM transfer 256 pJ,
  array leakage 0.08 pJ per processing element per cycle. FP16 multiply-accumulate and the INT8 add that replaces
  a multiply for 1-bit weights are scaled from the INT8 multiply-accumulate by the paper's Table 2 ratios (45 nm).
- **Precision:** SCALE-Sim counts elements; each precision packs them into 32-bit memory accesses
  (weights: FP16 2, INT8 4, 1-bit 32 per access; activations: FP16 2, INT8 4) and prices compute and
  register accesses by operand width.
- **Dynamic vs. leakage:** results are reported as dynamic energy (compute + register file + SRAM + DRAM)
  and leakage separately. Leakage is identical for all precisions here, because bit-width changes neither the
  array nor the cycle count in this model, and its per-cycle value is an assumption.

## Limitations

- Bit-widths enter only when counting accesses: cycle counts are those of SCALE-Sim, so no speedup is modeled,
  and real 1-bit hardware would also have smaller processing elements and less leakage.
- Partial sums are priced at the activation width. SCALE-Sim writes them to DRAM once per 64-row slice of the
  input dimension; real accelerators keep wider (e.g. 32-bit) partial sums, often on chip.
- With 64 KiB SRAMs, inputs of M = 256 tokens don't fit and are re-read from DRAM; larger SRAMs would change
  the large-M numbers.
- The attention matmuls, embeddings and LM head are not simulated (see `arithmetic.py` for their arithmetic share).
- The energy values are for comparisons under the same assumptions, not absolute predictions for a real chip.
