#!/bin/bash
#SBATCH --job-name=IR_temporal
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3G
#SBATCH --partition=gpu-a100
#SBATCH --gpus-per-task=1
#SBATCH --array=0-1
#SBATCH --output=logs/temporal_%A_%a.out
#SBATCH --error=logs/temporal_%A_%a.err

echo "Job started at: $(date)"
echo "Array task ID: $SLURM_ARRAY_TASK_ID"

cd ~/Information-Retrieval-Project

module load 2025
module load python/3.11.9
source recbole-env/bin/activate

mkdir -p logs results

# 0: temporal_uniform
# 1: temporal_popularity
EXPERIMENT_SETS=("temporal_uniform" "temporal_popularity")

EXPERIMENT_SET=${EXPERIMENT_SETS[$SLURM_ARRAY_TASK_ID]}

ln -sf "temporal_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" "logs/temporal_${EXPERIMENT_SET}.out"
ln -sf "temporal_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err" "logs/temporal_${EXPERIMENT_SET}.err"

echo "Running experiment set: $EXPERIMENT_SET on GPU"

python experiment_temporal_uniform_popular.py \
    --experiment-set $EXPERIMENT_SET

echo "$EXPERIMENT_SET finished at: $(date)"