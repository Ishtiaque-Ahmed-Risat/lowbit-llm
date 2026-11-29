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

`BitLinear` ([`model.py`](model.py)) follows the paper's Eq. 1–12: SubLN, per-tensor absmax activations,
zero-mean sign weights scaled by β = mean|W|, straight-through estimator. Quantization is simulated
(values on the low-bit grid, computed in bf16), so it measures accuracy, not speed.

## Results

Shakespeare char model (10.65M params), 1,500 steps, batch 32:

| Model | Val loss | Val perplexity |
|---|---|---|
| FP | 1.540 | 4.67 |
| W8A8 | 1.575 | 4.83 |
| BitNet W1A8 | 1.743 | 5.71 |

![Loss curves](assets/bitnet_loss.png)

## Outputs

```
results/<fp|w8a8|w1a8>/   ckpt.pt, metrics.csv, steps.csv, log.txt
results/plots/            figures, summary.csv
results-smoke/            same layout, from ./run.sh smoke
```

## Other datasets

Add `data/<name>/prepare.py` that writes `train.bin` and `val.bin` (`uint16` token ids), plus `meta.pkl` for a
custom vocabulary. See the existing folders in `data/`.

## Credits

- Authors: Ishtiaque Ahmed, Muin Mohammad Mozammel.
- [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy (MIT); original README in [`README_nanoGPT.md`](README_nanoGPT.md).
- Wang et al., *BitNet: Scaling 1-bit Transformers for Large Language Models*, [arXiv:2310.11453](https://arxiv.org/abs/2310.11453), 2023.

## License

MIT, see [`LICENSE`](LICENSE).
