#!/bin/bash
#SBATCH --job-name=IR_kfold              # Job name shown in queue
#SBATCH --time=04:00:00                  # Max runtime (4 hours — adjust if needed)
#SBATCH --ntasks=1                       # Single task
#SBATCH --cpus-per-task=4               # 4 CPU cores
#SBATCH --mem-per-cpu=3G                               # 16GB RAM
#SBATCH --partition=compute              # Use compute partition (no GPU needed)
#SBATCH --output=logs_IR/kfold_%j.out      # stdout log (%j = job ID)
#SBATCH --error=logs_IR/kfold_%j.err       # stderr log

# Print some info for debugging
echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"

# Navigate to project directory
cd ~/Information-Retrieval-Project

# Activate virtual environment
source recbole-env/bin/activate

# Create logs directory if it doesn't exist
mkdir -p logs
mkdir -p results

# Run the k-fold experiment
python run_kfold_experiment.py \
    --models BPR NeuMF LightGCN \
    --k 5 \
    --dataset ml-1m \
    --seed 42 \
    --output-path results/kfold_uniform_results.json

echo "Job finished at: $(date)"