#!/bin/bash
#SBATCH --job-name=IR_cutoff
#SBATCH --time=05:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3G
#SBATCH --partition=compute
#SBATCH --output=logs/cutoff_%j.out
#SBATCH --error=logs/cutoff_%j.err

echo "Job started at: $(date)"

cd ~/Information-Retrieval-Project

module load 2025
module load python/3.11.9
source recbole-env/bin/activate

mkdir -p logs results

python run_cutoff_sweep.py

echo "Cutoff sweep finished at: $(date)"