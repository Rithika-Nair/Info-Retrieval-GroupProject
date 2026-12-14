#!/bin/bash
#SBATCH --job-name=trqa_baseline
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00

set -e

export COURSE="/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER"

cd "$COURSE"
source setup.sh .venv-vllm

DATASET="${1:?Specify wiki1 or ecommerce}"

case "$DATASET" in
    wiki1)
        TRQA_DATASET="wikidata"
        ;;
    ecommerce)
        TRQA_DATASET="synthetic_ecommerce"
        ;;
    *)
        echo "Invalid dataset: $DATASET"
        exit 1
        ;;
esac

cd "$HOME/total-recall-qa"

echo "Dataset: $DATASET"
echo "Started: $(date)"

python -u c5_task_evaluation/run_evalution.py \
    --pipeline retrieval \
    --dataset "$TRQA_DATASET" \
    --subset val \
    --retriever rerank_l6 \
    --dataset_file "$COURSE/phase1/data/$DATASET/validation_queries.jsonl" \
    --qrel_file "$COURSE/phase1/data/$DATASET/validation_qrels.txt" \
    --corpus_path "$COURSE/phase1/data/$DATASET/corpus.jsonl" \
    --index_dir "$COURSE/phase1/indices/$DATASET" \
    --retrieval_eval_ks 3 10 100 1000 \
    --devices 0 \
    --seed 42 \
    --output_dir "$COURSE/phase1/results/baseline/$DATASET"

echo "Finished: $(date)"
