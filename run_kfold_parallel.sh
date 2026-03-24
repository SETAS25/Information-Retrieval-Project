#!/bin/bash
#SBATCH --job-name=IR_kfold
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3G
#SBATCH --partition=compute
#SBATCH --array=0-14
#SBATCH --output=logs/kfold_%A_%a.out
#SBATCH --error=logs/kfold_%A_%a.err

echo "Job started at: $(date)"
echo "Array task ID: $SLURM_ARRAY_TASK_ID"

cd ~/Information-Retrieval-Project

module load 2025
module load python/3.11.9
source recbole-env/bin/activate

mkdir -p logs results

# Map array index → model and fold
# 0-4:   BPR      folds 0-4
# 5-9:   NeuMF    folds 0-4
# 10-14: LightGCN folds 0-4
MODELS=("BPR" "BPR" "BPR" "BPR" "BPR" \
        "NeuMF" "NeuMF" "NeuMF" "NeuMF" "NeuMF" \
        "LightGCN" "LightGCN" "LightGCN" "LightGCN" "LightGCN")
FOLDS=(0 1 2 3 4 \
       0 1 2 3 4 \
       0 1 2 3 4)

MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
FOLD=${FOLDS[$SLURM_ARRAY_TASK_ID]}

echo "Running: $MODEL on fold $FOLD"

python run_kfold_experiment.py \
    --models $MODEL \
    --k 5 \
    --folds $FOLD \
    --dataset ml-1m \
    --seed 42 \
    --output-path results/kfold_${MODEL}_fold${FOLD}_results.json

echo "$MODEL fold $FOLD finished at: $(date)"