#!/bin/bash
# Run this to check how many jobs have completed

TOTAL=15
DONE=$(ls results/kfold_*_fold*_results.json 2>/dev/null | wc -l)
RUNNING=$(squeue -u $USER --array | grep IR_kfold | wc -l)

echo "Progress: $DONE / $TOTAL jobs completed"
echo "Currently running: $RUNNING jobs"
echo ""

if [ $DONE -eq $TOTAL ]; then
    echo "All jobs done! Run: python merge_kfold_results.py"
else
    echo "Still waiting on $((TOTAL - DONE)) jobs..."
    echo ""
    squeue -u $USER --array
fi