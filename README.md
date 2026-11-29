# lowbit-llm

Low-bit LLM training in PyTorch, starting with a reproduction of
[BitNet](https://arxiv.org/abs/2310.11453) (1-bit weights, 8-bit activations) on [nanoGPT](https://github.com/karpathy/nanoGPT).

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
./run.sh smoke                              # end-to-end check: tests, 20 steps per model, plots
./run.sh smoke cpu                          # the same on CPU
./run.sh all                                # train fp, w8a8, w1a8, then plot
STEPS=3000 ./run.sh w1a8                    # one model, more steps
./run.sh sample w1a8 "ROMEO:"               # generate text, saved to results/w1a8/samples.txt
./run.sh ptq                                # quantize the trained FP model afterwards vs. the trained models
./run.sh energy                             # energy estimates, see energy/README.md (needs SCALE-Sim)
RESULTS_DIR=results/exp1 ./run.sh all       # separate output folder per experiment
```

All modes and settings are listed at the top of [`run.sh`](run.sh).

## What it does

`--quant` replaces the linear layers inside the Transformer blocks:

| `--quant` | Weights | Activations |
|---|---|---|
| `fp` | bf16 (`nn.Linear`) | bf16 |
| `w8a8` | 8-bit absmax | 8-bit absmax |
| `w1a8` | 1-bit ±β (BitNet) | 8-bit absmax |

`BitLinear` ([`model.py`](model.py)) follows the paper's Eq. 1-12: SubLN, per-tensor absmax activations,
zero-mean sign weights scaled by β = mean|W|, straight-through estimator. Quantization is simulated
(values on the low-bit grid, computed in bf16), so it measures accuracy, not speed.

## Results

Character-level Shakespeare model, 10.65M parameters, 1,500 training steps.
All losses are on the full validation set.

### 1. Training with 1-bit weights

| Model | Val loss | Perplexity |
|---|---|---|
| FP (bf16) | 1.538 | 4.65 |
| W8A8 | 1.575 | 4.83 |
| BitNet W1A8 | 1.735 | 5.67 |

![Loss curves](assets/bitnet_loss.png)

BitNet trains stably. At this small scale, 1-bit weights cost 22% in perplexity. The paper reports 12% at 6.7B parameters.

### 2. Quantize after training, or train quantized?

We round the trained FP model to fewer bits after training (PTQ) and compare it with the models trained with quantized weights (QAT).

![PTQ vs QAT](results/summary/ptq.png)

Rounding after training works down to 4 bits. At 1 bit it fails: perplexity 17.4, worse than a simple table of character pairs (12.0).
BitNet, trained with 1-bit weights from the start, reaches 5.67. This matches the paper's Table 3.

### 3. Energy

These are estimates, not measurements. [`energy/arithmetic.py`](energy/arithmetic.py) reproduces the paper's energy table (Table 1).
[`energy/simulate.py`](energy/simulate.py) adds memory traffic, using [SCALE-Sim](https://github.com/scalesim-project/scale-sim-v3) and a 40 nm energy model.
See [`energy/README.md`](energy/README.md) for the details.

![Energy per token](results/summary/energy_per_token.png)

If we count only arithmetic, as the paper does, 1-bit linear layers use 50x less energy than FP16 (at 45 nm).
With memory included, the saving is 14.6x when the model generates one token at a time, and 4.5x for 256 tokens at once.
Memory traffic dominates the energy. Compared with FP16, 1-bit weights make weight traffic 16x smaller, but activation traffic only 2x.
With one token at a time, weight traffic dominates, so the saving is large. With many tokens, activations dominate.

## Outputs

```
results/<fp|w8a8|w1a8>/   ckpt.pt, metrics.csv, steps.csv, log.txt
results/plots/            training figures, summary.csv
results/summary/          final tables and figures (tracked): ptq, energy
results-smoke/            same layout, from ./run.sh smoke
```

## Other datasets

Add `data/<name>/prepare.py` that writes `train.bin` and `val.bin` (`uint16` token ids), plus `meta.pkl` for a
custom vocabulary. See the existing folders in `data/`.

## Credits

- Authors: Ishtiaque Ahmed, Muin Mohammad Mozammel.
- [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy (MIT). Original README in [`README_nanoGPT.md`](README_nanoGPT.md).
- Wang et al., *BitNet: Scaling 1-bit Transformers for Large Language Models*, [arXiv:2310.11453](https://arxiv.org/abs/2310.11453), 2023.

## License

MIT, see [`LICENSE`](LICENSE).
