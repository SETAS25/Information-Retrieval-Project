#!/bin/bash
#SBATCH --job-name=IR_extract
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3G
#SBATCH --partition=compute
#SBATCH --array=0-35%10
#SBATCH --output=logs/extract_%A_%a.out
#SBATCH --error=logs/extract_%A_%a.err

echo "Job started at: $(date)"
echo "Task ID: $SLURM_ARRAY_TASK_ID"

cd ~/Information-Retrieval-Project

module load 2025
module load python/3.11.9
source recbole-env/bin/activate

mkdir -p logs recommendations

python master_extract_recommendations.py --task-id $SLURM_ARRAY_TASK_ID

echo "Task $SLURM_ARRAY_TASK_ID finished at: $(date)"