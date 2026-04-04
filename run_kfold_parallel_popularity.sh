#!/bin/bash
#SBATCH --job-name=IR_kfold_popularity
#SBATCH --time=5:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3G
#SBATCH --partition=gpu-a100
#SBATCH --gpus-per-task=1
#SBATCH --array=0-14%1
#SBATCH --output=logs/kfold_popularity_%A_%a.out
#SBATCH --error=logs/kfold_popularity_%A_%a.err

echo "Job started at: $(date)"
echo "Array task ID: $SLURM_ARRAY_TASK_ID"

cd ~/Information-Retrieval-Project
module load 2025
module load python/3.11.9
source recbole-env/bin/activate
mkdir -p logs results

# 0-4:   BPR      folds 1-5
# 5-9:   NeuMF    folds 1-5
# 10-14: LightGCN folds 1-5
MODELS=(
    "BPR" "BPR" "BPR" "BPR" "BPR"
    "NeuMF" "NeuMF" "NeuMF" "NeuMF" "NeuMF"
    "LightGCN" "LightGCN" "LightGCN" "LightGCN" "LightGCN"
)
FOLDS=(1 2 3 4 5 1 2 3 4 5 1 2 3 4 5)

MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
FOLD=${FOLDS[$SLURM_ARRAY_TASK_ID]}

ln -sf "kfold_uni100_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" "logs/kfold_uni100_${MODEL}_fold${FOLD}.out"
ln -sf "kfold_uni100_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err" "logs/kfold_uni100_${MODEL}_fold${FOLD}.err"

echo "Running: $MODEL fold $FOLD (popularity kfold)"

python run_kfold_experiment_popularity.py \
    --model $MODEL \
    --fold  $FOLD

echo "$MODEL fold $FOLD finished at: $(date)"