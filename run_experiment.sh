#!/bin/bash
#SBATCH --job-name=IR_temporal_full
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3G
#SBATCH --partition=compute
#SBATCH --output=logs/temporal_full_%j.out
#SBATCH --error=logs/temporal_full_%j.err

echo "Job started at: $(date)"

cd ~/Information-Retrieval-Project

module load 2025
module load python/3.11.9
source recbole-env/bin/activate

mkdir -p logs results

python run_temporal_fullranking.py --experiment-set temporal_fullranking

echo "Job finished at: $(date)"