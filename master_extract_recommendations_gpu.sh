#!/bin/bash
#SBATCH --job-name=IR_extract_all
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3G
#SBATCH --partition=gpu-a100
#SBATCH --gpus-per-task=1
#SBATCH --output=logs/extract_all_%j.out
#SBATCH --error=logs/extract_all_%j.err

echo "Extraction started at: $(date)"

cd ~/Information-Retrieval-Project

module load 2025
module load python/3.11.9
source recbole-env/bin/activate

mkdir -p logs recommendations

python master_extract_recommendations.py

echo "Extraction finished at: $(date)"