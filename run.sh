#!/usr/bin/env bash
# BitNet reproduction: train FP / W8A8 / BitNet W1A8 nanoGPT models with identical settings, then plot.
#
# Usage:
#   ./run.sh smoke   # quick end-to-end check (~1-2 min on GPU): unit tests, 20 steps per model, plots
#   ./run.sh smoke cpu   # the same on a given device (cpu, cuda, cuda:1, ...)
#   ./run.sh test    # BitLinear unit tests only
#   ./run.sh data    # create data/$DATASET/train.bin and val.bin with its prepare.py (done automatically when missing)
#   ./run.sh fp      # FP baseline (nn.Linear)
#   ./run.sh w8a8    # 8-bit weights, 8-bit activations (BitLinear)
#   ./run.sh w1a8    # BitNet: 1-bit weights, 8-bit activations (BitLinear)
#   ./run.sh plot    # figures + summary.csv into $RESULTS_DIR/plots/
#   ./run.sh all     # fp, w8a8, w1a8, then plot
#   ./run.sh sample w1a8 "ROMEO:"   # generate text from a trained model, saved to $RESULTS_DIR/w1a8/samples.txt
#   ./run.sh ptq     # quantize the trained FP model afterwards (PTQ) vs. the trained W8A8/W1A8 models (QAT),
#                    # full validation set, into $RESULTS_DIR/summary/ptq.csv and ptq.png (needs fp, w8a8, w1a8 first)
#   ./run.sh energy  # energy estimates (arithmetic only, then SCALE-Sim with memory), see energy/README.md
#
# Every parameter below can be overridden from the environment, e.g.
#   STEPS=3000 ./run.sh w1a8
#   DEVICE=cpu ./run.sh smoke
#
# Optional, in a second terminal, to watch the GPU temperature:
#   watch -n 5 nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv

set -euo pipefail

# ---- parameters: keep them identical for all three models ----
STEPS=${STEPS:-1500}                  # training steps per model (3000 if the GPU stays cool)
BATCH_SIZE=${BATCH_SIZE:-32}          # 64 runs out of memory headroom on the 4 GB RTX 3050 for BitLinear
EVAL_INTERVAL=${EVAL_INTERVAL:-100}   # evaluate (metrics.csv row) every N steps
EVAL_ITERS=${EVAL_ITERS:-20}          # batches averaged per evaluation
LOG_INTERVAL=${LOG_INTERVAL:-10}      # steps.csv row (batch loss, grad norm, step time) every N steps
CONFIG=${CONFIG:-config/train_shakespeare_char.py}   # official nanoGPT config: 10.65M params, char-level Shakespeare
DATASET=${DATASET:-shakespeare_char} # folder in data/ with train.bin and val.bin (uint16 token ids), optional meta.pkl
RESULTS_DIR=${RESULTS_DIR:-results}  # runs go to $RESULTS_DIR/<fp|w8a8|w1a8>, plots to $RESULTS_DIR/plots
DEVICE=${DEVICE:-$(python3 -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")}
NUM_SAMPLES=${NUM_SAMPLES:-3}         # ./run.sh sample: number of texts
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-300} # ./run.sh sample: tokens per text
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
# ---------------------------------------------------------------

cd "$REPO_DIR"

data() {
    local dir="data/$DATASET"
    if [ ! -f "$dir/train.bin" ] || [ ! -f "$dir/val.bin" ]; then
        if [ ! -f "$dir/prepare.py" ]; then
            echo "$dir/ has no train.bin and val.bin, and no prepare.py to create them" >&2
            exit 1
        fi
        python3 "$dir/prepare.py"
    fi
}

# train <quant> <out_dir> [extra train.py arguments...]
train() {
    local quant=$1 out_dir=$2
    shift 2
    data
    mkdir -p "$out_dir"
    python3 -u train.py "$CONFIG" \
        --quant="$quant" --dataset="$DATASET" --out_dir="$out_dir" --device="$DEVICE" \
        --batch_size="$BATCH_SIZE" --max_iters="$STEPS" --lr_decay_iters="$STEPS" \
        --eval_interval="$EVAL_INTERVAL" --eval_iters="$EVAL_ITERS" --log_interval="$LOG_INTERVAL" \
        --log_flip_rate=True --compile=False "$@" 2>&1 | tee "$out_dir/log.txt"
}

# sample <quant> [prompt]: generate text from $RESULTS_DIR/<quant>/ckpt.pt and save it next to the checkpoint
sample() {
    local dir="$RESULTS_DIR/$1"
    if [ ! -f "$dir/ckpt.pt" ]; then
        echo "no checkpoint in $dir/, train it first: ./run.sh $1" >&2
        exit 1
    fi
    python3 sample.py --out_dir="$dir" --start="${2:-ROMEO:}" --device="$DEVICE" \
        --num_samples="$NUM_SAMPLES" --max_new_tokens="$MAX_NEW_TOKENS" | tee "$dir/samples.txt"
}

# fail "<message>": print it and exit non-zero
fail() {
    echo "SMOKE TEST FAILED: $1" >&2
    exit 1
}

smoke() {
    echo "== smoke test on $DEVICE =="
    python3 test_bitlinear.py || fail "unit tests"
    rm -rf results-smoke
    for quant in fp w8a8 w1a8; do
        STEPS=20 BATCH_SIZE=8 EVAL_INTERVAL=10 EVAL_ITERS=2 LOG_INTERVAL=5 \
            train "$quant" "results-smoke/$quant" > /dev/null || fail "training $quant (see results-smoke/$quant/log.txt)"
        for f in ckpt.pt metrics.csv steps.csv; do
            [ -f "results-smoke/$quant/$f" ] || fail "$quant: results-smoke/$quant/$f missing"
        done
        # training loss (column 3 of metrics.csv) must drop from the first to the last evaluation
        awk -F, 'NR == 2 {first = $3} END {exit !($3 < first)}' "results-smoke/$quant/metrics.csv" \
            || fail "$quant: training loss did not decrease"
        echo "[PASS] $quant: trained 20 steps, loss decreased, checkpoint and CSVs written"
    done
    python3 plot.py --prefix results-smoke/ --outdir results-smoke/plots > /dev/null || fail "plot.py"
    [ -f results-smoke/plots/loss.png ] && [ -f results-smoke/plots/summary.csv ] || fail "plots missing"
    echo "[PASS] plot.py: figures written to results-smoke/plots/"
    echo "== smoke test passed =="
}

case "${1:-}" in
    smoke) DEVICE=${2:-$DEVICE}; smoke ;;
    test) python3 test_bitlinear.py ;;
    data) data ;;
    fp|w8a8|w1a8) train "$1" "$RESULTS_DIR/$1" ;;
    sample)
        case "${2:-}" in
            fp|w8a8|w1a8) sample "$2" "${3:-}" ;;
            *) echo "usage: $0 sample {fp|w8a8|w1a8} [prompt]" >&2; exit 1 ;;
        esac ;;
    ptq) python3 ptq_eval.py --results "$RESULTS_DIR" --outdir "$RESULTS_DIR/summary" --device "$DEVICE" ;;
    energy) python3 energy/arithmetic.py && python3 energy/simulate.py ;;
    plot) python3 plot.py --prefix "$RESULTS_DIR/" --outdir "$RESULTS_DIR/plots" ;;
    all)
        for quant in fp w8a8 w1a8; do train "$quant" "$RESULTS_DIR/$quant"; done
        python3 plot.py --prefix "$RESULTS_DIR/" --outdir "$RESULTS_DIR/plots" ;;
    *) echo "usage: $0 {smoke [device]|test|data|fp|w8a8|w1a8|plot|ptq|energy|all|sample <model> [prompt]}" >&2; exit 1 ;;
esac
