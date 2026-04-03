#!/bin/bash
#SBATCH --job-name=IR_train
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3G
#SBATCH --partition=compute
#SBATCH --array=0-5
#SBATCH --output=logs/train_%A_%a.out
#SBATCH --error=logs/train_%A_%a.err

echo "Job started at: $(date)"
echo "Array task ID: $SLURM_ARRAY_TASK_ID"

cd ~/Information-Retrieval-Project

module load 2025
module load python/3.11.9
source recbole-env/bin/activate

mkdir -p logs results

# MODELS=(   "LightGCN"                  "LightGCN"              "BPR"                    "BPR"               "NeuMF"                  "NeuMF"            )
MODELS=( "BPR"                    "BPR"     )
# CONFIGS=(  "config/light_popular.yaml" "config/light_uni100.yaml" "config/bpr_popular.yaml" "config/bpr_uni100.yaml" "config/neu_popular.yaml" "config/neu_uni100.yaml" )
CONFIGS=(  "config/brf_popular.yaml" "config/brf_uni100.yaml")
# PROTOCOLS=("popular"                   "full"                   "popular"                "full"              "popular"                "full"             )
PROTOCOLS=("popular"                   "full")

MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}
PROTOCOL=${PROTOCOLS[$SLURM_ARRAY_TASK_ID]}

# Create descriptive symlinks so you can find logs by name
JOB_ID=${SLURM_ARRAY_JOB_ID}
TASK_ID=${SLURM_ARRAY_TASK_ID}
ln -sf "train_${JOB_ID}_${TASK_ID}.out" "logs/train_${MODEL}_${PROTOCOL}.out"
ln -sf "train_${JOB_ID}_${TASK_ID}.err" "logs/train_${MODEL}_${PROTOCOL}.err"

echo "Running: $MODEL | $PROTOCOL | $CONFIG"

python run_experiment.py \
    --model $MODEL \
    --config $CONFIG \
    --protocol $PROTOCOL

echo "$MODEL $PROTOCOL finished at: $(date)"
