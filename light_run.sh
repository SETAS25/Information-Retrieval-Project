#!/bin/bash
#SBATCH --job-name=IR_lightgcn
#SBATCH --time=02:00:00           # ← 90 min, much more generous
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3G
#SBATCH --partition=compute
#SBATCH --array=0-4               # ← just 5 jobs, one per fold
#SBATCH --output=logs/lightgcn_%A_%a.out
#SBATCH --error=logs/lightgcn_%A_%a.err

echo "Job started at: $(date)"
echo "LightGCN fold: $SLURM_ARRAY_TASK_ID"

cd ~/Information-Retrieval-Project
module load 2025
module load python/3.11.9
source recbole-env/bin/activate

mkdir -p logs results

python run_kfold_experiment.py \
    --models LightGCN \
    --k 5 \
    --folds $SLURM_ARRAY_TASK_ID \
    --dataset ml-1m \
    --seed 42 \
    --output-path results/kfold_LightGCN_fold${SLURM_ARRAY_TASK_ID}_results.json

echo "LightGCN fold $SLURM_ARRAY_TASK_ID finished at: $(date)"