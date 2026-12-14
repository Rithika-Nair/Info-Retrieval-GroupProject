#!/bin/bash
#SBATCH --job-name=trqa-react
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-large
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=06:00:00

set -eo pipefail

# Experiment arguments
DATASET="${1:?Specify wiki1 or ecommerce}"
VARIANT="${2:?Specify baseline or early}"
NUM_SHARDS="${3:-1}"
SHARD_ID="${4:-0}"

case "$DATASET" in
    wiki1|ecommerce) ;;
    *) echo "Invalid dataset"; exit 1 ;;
esac

case "$VARIANT" in
    baseline|early) ;;
    *) echo "Invalid variant"; exit 1 ;;
esac

# Environment
export COURSE="/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER"
export REPO="$HOME/total-recall-qa"

cd "$COURSE"
source setup.sh .venv-vllm

set -u

DATA_DIR="$COURSE/phase1/data/$DATASET"
INDEX_DIR="$COURSE/phase1/indices/$DATASET"
OUT_DIR="$COURSE/phase1/results/react_main/$DATASET/$VARIANT"
LOG_DIR="$COURSE/phase1/logs/jobs/$SLURM_JOB_ID"

mkdir -p "$OUT_DIR" "$LOG_DIR"

echo "Job: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Dataset: $DATASET"
echo "Variant: $VARIANT"
echo "Shard: $SHARD_ID of $NUM_SHARDS"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Started: $(date)"

nvidia-smi

# Identify allocated GPUs
IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"

if [[ "${#GPUS[@]}" -ne 3 ]]; then
    echo "Expected exactly three allocated GPUs"
    exit 1
fi

# Server environment
export PYTHONPATH="$HOME/DRA_Uncertainty/src"
export DRA_MODELS_DIR="$COURSE/models"
export DRA_VLLM_LOG_DIR="$LOG_DIR/vllm"
export VLLM_RPC_BASE_PATH="$(mktemp -d /tmp/vllm-${SLURM_JOB_ID}-XXXXXX)"

export VLLM_PORT="$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"

export VLLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
export VLLM_HEALTH_URL="http://127.0.0.1:${VLLM_PORT}/health"

echo "Selected vLLM port: $VLLM_PORT"
export VLLM_MODEL="Qwen/Qwen2.5-7B-Instruct"

mkdir -p "$DRA_VLLM_LOG_DIR"

# Avoid interfering with an existing server
if curl -s --max-time 2 "$VLLM_HEALTH_URL" >/dev/null; then
    echo "Port $VLLM_PORT is already serving HTTP"
    exit 1
fi

# Launch server
python -u "$HOME/launch_trqa_vllm_batch.py" \
    > "$LOG_DIR/server.log" 2>&1 &

SERVER_PID=$!

cleanup() {
    echo "Cleaning up server..."
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    rm -rf "$VLLM_RPC_BASE_PATH"
}

trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# Wait for server readiness (maximum 20 minutes)
READY=0

for ((i=0; i<120; i++)); do

    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Server process exited unexpectedly"
        tail -n 50 "$LOG_DIR/server.log"
        exit 1
    fi

    if grep -q "Server ready:" "$LOG_DIR/server.log" && \
    	curl -fs --max-time 5 \
        	"$VLLM_HEALTH_URL" >/dev/null; then
    	READY=1
    	break
    fi

    sleep 10
done

if [[ "$READY" -ne 1 ]]; then
    echo "Server readiness timeout"
    exit 1
fi

echo "Server ready at $(date)"
cat "$LOG_DIR/server.log"

# Verify that the server is serving the intended model
curl -fs --max-time 10 "$VLLM_BASE_URL/models" | \
    python -c '
import json
import os
import sys

models = [m["id"] for m in json.load(sys.stdin)["data"]]
expected = os.environ["VLLM_MODEL"]

print("Available models:", models)

if expected not in models:
    sys.exit(f"ERROR: Expected model {expected} not found")

print("Model verification passed:", expected)
'
# Evaluation environment
cd "$REPO"

export PYTHONPATH="$REPO:$REPO/c5_task_evaluation"

# Third allocated GPU reserved for MiniLM
export CUDA_VISIBLE_DEVICES="${GPUS[2]}"

echo "Evaluation GPU: $CUDA_VISIBLE_DEVICES"

python -c "import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0))"

# Run experiment
python -u run_react_eval.py \
    --queries "$DATA_DIR/validation_queries.jsonl" \
    --qrels "$DATA_DIR/validation_qrels.txt" \
    --corpus-path "$DATA_DIR/corpus.jsonl" \
    --index-dir "$INDEX_DIR" \
    --out-dir "$OUT_DIR" \
    --model "$VLLM_MODEL" \
    --base-url "$VLLM_BASE_URL" \
    --variant "$VARIANT" \
    --retriever-name rerank_l6 \
    --max-iter 20 \
    --retrieval-topk 3 \
    --retrieval-eval-ks 3 10 100 1000 \
    --temperature 0.7 \
    --num-shards "$NUM_SHARDS" \
    --shard-id "$SHARD_ID" \
    --resume \
    2>&1 | tee "$LOG_DIR/evaluation.log"

echo "Evaluation process completed at $(date)"
