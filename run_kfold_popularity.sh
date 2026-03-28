#!/bin/bash
#SBATCH --job-name=IR_kfold_pop100
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3G
#SBATCH --partition=gpu-a100
#SBATCH --gpus-per-task=1
#SBATCH --array=0-4
#SBATCH --output=logs/kfold_pop100_%A_%a.out
#SBATCH --error=logs/kfold_pop100_%A_%a.err

echo "Job started at: $(date)"
echo "Array task ID: $SLURM_ARRAY_TASK_ID"

cd ~/Information-Retrieval-Project

module load 2025
module load python/3.11.9
source recbole-env/bin/activate

mkdir -p logs results

MODELS=("LightGCN" "LightGCN" "LightGCN" "LightGCN" "LightGCN")
FOLDS=(1 2 3 4 5)

MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
FOLD=${FOLDS[$SLURM_ARRAY_TASK_ID]}

echo "Running: $MODEL on fold $FOLD (pop100) on GPU"

python run_kfold_popularity_parallel.py \
    --model $MODEL \
    --fold $FOLD

echo "$MODEL fold $FOLD finished at: $(date)"