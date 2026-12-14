#!/bin/bash
#SBATCH --job-name=react-eval
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/react-eval-%A_%a.out
#SBATCH --error=logs/react-eval-%A_%a.err

# ReAct evaluation as a Slurm array job.
#
# These tasks are vLLM *clients*, so they need no GPU: the single GPU is held
# by the vLLM server. Running N shards against one server is how we get
# throughput, because vLLM batches the concurrent requests server-side.
#
# SUBMIT
#   mkdir -p logs
#   export VLLM_BASE_URL="http://<node>:<port>/v1"
#
#   jid=$(sbatch --parsable --array=0-3 slurm_react_eval.sh)
#   sbatch --dependency=afterok:$jid --array=0-0 \
#          --export=ALL,MERGE_ONLY=1 slurm_react_eval.sh
#
# The second job merges the shard files once every array task has finished.
# Re-submitting the same array after a timeout is safe: --resume skips queries
# already present in this shard's file or in the merged file.

set -euo pipefail

: "${REPO:=$PROJECT/total-recall-qa}"
: "${SCRIPTS:=$PROJECT/ir_react}"
: "${OUT_DIR:=$PROJECT/runs/react_wiki1_val}"
: "${QUERIES:=$PROJECT/data/queries_wiki1_validation.jsonl}"
: "${QRELS:=$PROJECT/data/trec_qrels_wiki1_validation.txt}"
: "${RETRIEVER_MODULE:=group_retrieval}"
: "${RETRIEVER_METHOD:=minilm}"
: "${NUM_SHARDS:=4}"
: "${MAX_ITER:=20}"
: "${RETRIEVAL_TOPK:=3}"
: "${MERGE_ONLY:=0}"

if [[ -z "${VLLM_BASE_URL:-}" && "$MERGE_ONLY" != "1" ]]; then
  echo "VLLM_BASE_URL is not set. Export it before submitting." >&2
  exit 1
fi

# The scripts import c5_task_evaluation and utils from the repo.
export PYTHONPATH="$REPO:$SCRIPTS:${PYTHONPATH:-}"

cd "$SCRIPTS"

COMMON=(
  --queries           "$QUERIES"
  --qrels             "$QRELS"
  --out-dir           "$OUT_DIR"
  --retriever-module  "$RETRIEVER_MODULE"
  --retriever-method  "$RETRIEVER_METHOD"
  --max-iter          "$MAX_ITER"
  --retrieval-topk    "$RETRIEVAL_TOPK"
  --num-shards        "$NUM_SHARDS"
)

if [[ "$MERGE_ONLY" == "1" ]]; then
  echo "merging $NUM_SHARDS shards in $OUT_DIR"
  python3 run_react_eval.py --out-dir "$OUT_DIR" --num-shards "$NUM_SHARDS" --merge
  exit 0
fi

SHARD_ID="${SLURM_ARRAY_TASK_ID:-0}"
echo "shard $SHARD_ID of $NUM_SHARDS -> $VLLM_BASE_URL"

python3 run_react_eval.py "${COMMON[@]}" --shard-id "$SHARD_ID" --resume
