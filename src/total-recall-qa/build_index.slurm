#!/bin/bash
#SBATCH --job-name=trqa_bm25
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00

set -e

export COURSE="/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER"

cd "$COURSE"
source setup.sh .venv-vllm

DATASET="${1:?Specify wiki1 or ecommerce}"

REPO="$HOME/total-recall-qa"
CORPUS="$COURSE/phase1/data/$DATASET/corpus.jsonl"
SAVE_DIR="$COURSE/phase1/indices/$DATASET"

mkdir -p "$SAVE_DIR"

echo "Dataset: $DATASET"
echo "Corpus: $CORPUS"
echo "Index destination: $SAVE_DIR"
echo "Started: $(date)"

python -u "$REPO/c2_corpus_creation/index_builder.py" \
    --retrieval_method bm25 \
    --corpus_path "$CORPUS" \
    --save_dir "$SAVE_DIR"

echo "Finished: $(date)"
