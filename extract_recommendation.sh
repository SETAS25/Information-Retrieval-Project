#!/bin/bash
#SBATCH --job-name=IR_extract
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3G
#SBATCH --partition=compute
#SBATCH --output=logs/extract_%j.out
#SBATCH --error=logs/extract_%j.err

echo "Extraction job started at: $(date)"

cd ~/Information-Retrieval-Project

module load 2025
module load python/3.11.9
source recbole-env/bin/activate

mkdir -p logs recommendations

python extract_recommendations.py

echo "Extraction finished at: $(date)"