import json
import glob
import os

# Group files by protocol
protocols = ['full', 'popular']

for protocol in protocols:
    merged = {}
    files = glob.glob(f"results/{protocol}_*_results.json")
    
    for filepath in files:
        with open(filepath) as f:
            data = json.load(f)
        
        model = data['model']
        metrics = data['metrics']
        
        # Keep only the three core metrics
        merged[model] = {
            'recall@10': metrics['recall@10'],
            'ndcg@10':   metrics['ndcg@10'],
            'hit@10':    metrics['hit@10']
        }
    
    output_path = f"results/random_{protocol}_results.json"
    with open(output_path, 'w') as f:
        json.dump(merged, f, indent=2)
    
    print(f"Saved: {output_path}")
    print(json.dumps(merged, indent=2))
    print()