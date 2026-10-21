#!/usr/bin/env bash
# BitNet seminar, Phases 1-3: train FP / W8A8 / BitNet W1A8 nanoGPT models with identical settings, then plot.
#
# Usage (run one step at a time, each after the previous one finished):
#   ./run_experiments.sh fp      # FP baseline (nn.Linear)
#   ./run_experiments.sh w8a8    # 8-bit weights, 8-bit activations (BitLinear)
#   ./run_experiments.sh w1a8    # BitNet: 1-bit weights, 8-bit activations (BitLinear)
#   ./run_experiments.sh plot    # figures + summary.csv into results/plots/
#
# Optional, in a second terminal, to watch the GPU temperature:
#   watch -n 5 nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv

set -euo pipefail

# ---- parameters: keep them identical for all three models ----
STEPS=1500              # training steps per model (3000 if the GPU stays cool)
BATCH_SIZE=32           # 64 runs out of memory headroom on the 4 GB RTX 3050 for BitLinear
EVAL_INTERVAL=100       # evaluate (metrics.csv row) every N steps
EVAL_ITERS=20           # batches averaged per evaluation
LOG_INTERVAL=10         # steps.csv row (batch loss, grad norm, step time) every N steps
CONFIG=config/train_shakespeare_char.py   # official nanoGPT config: 10.65M params, char-level Shakespeare
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
# ---------------------------------------------------------------

cd "$REPO_DIR"

train() {
    local quant=$1
    mkdir -p "results/$quant"
    python3 -u train.py "$CONFIG" \
        --quant="$quant" --out_dir="results/$quant" \
        --batch_size="$BATCH_SIZE" --max_iters="$STEPS" --lr_decay_iters="$STEPS" \
        --eval_interval="$EVAL_INTERVAL" --eval_iters="$EVAL_ITERS" --log_interval="$LOG_INTERVAL" \
        --log_flip_rate=True --compile=False 2>&1 | tee "results/$quant/log.txt"
}

case "${1:-}" in
    fp|w8a8|w1a8) train "$1" ;;
    plot) python3 plot.py ;;
    *) echo "usage: $0 {fp|w8a8|w1a8|plot}" >&2; exit 1 ;;
esac
