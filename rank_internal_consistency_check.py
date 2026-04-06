import json
import rbo
import numpy as np
from itertools import combinations
from pathlib import Path

def calculate_stability_for_model(model_folder, p=0.9):
    """Calculates mean RBO across folds for all users in a specific model folder."""
    path = Path(model_folder)
    json_files = sorted(list(path.glob("*.json")))
    
    if not json_files:
        print(f"No JSON files found in {model_folder}")
        return None

    # Load all folds: {fold_name: {user_id: [items]}}
    folds_data = {}
    for f in json_files:
        with open(f, 'r') as file:
            # We must ensure keys are compared correctly (consistent types)
            data = json.load(file)
            folds_data[f.stem] = {str(k): v for k, v in data.items()}

    fold_names = list(folds_data.keys())
    print(f"Fold Names: {fold_names}")
    
    all_users = set().union(*(d.keys() for d in folds_data.values()))
    print(f"Number of users: {len(all_users)}")
    
    user_rbos = []

    for user in all_users:
        pair_scores = []
        for f1, f2 in combinations(fold_names, 2):
            if user in folds_data[f1] and user in folds_data[f2]:
                list_a = folds_data[f1][user]
                list_b = folds_data[f2][user]
                
                # --- FIX START ---
                # Using the syntax from your compute_rbo.py script:
                score = rbo.RankingSimilarity(list_a, list_b).rbo(p=p)
                # --- FIX END ---
                
                pair_scores.append(score)
        
        if pair_scores:
            user_rbos.append(np.mean(pair_scores))

    return np.mean(user_rbos) if user_rbos else 0.0

# --- Main Execution ---

# Update this to your local root path
root_dir = Path("recommendations/kfold_uniform")
models = ["BPR_folds", "LightCGN_folds", "NeuMF_folds"]

final_results = {}

print(f"{'Model':<20} | {'Internal Stability (Mean RBO)':<10}")
print("-" * 50)

for model in models:
    model_path = root_dir / model
    if model_path.exists():
        stability_score = calculate_stability_for_model(model_path)
        final_results[model] = {
            "mean_internal_rbo": round(float(stability_score), 4),
            "status": "Stable" if stability_score > 0.6 else "Highly Variant"
        }
        print(f"{model:<20} | {stability_score:.4f}")
    else:
        print(f"Warning: Folder {model} not found.")

# Save consolidated results
output_file = "model_consistency_report_uniform.json"
with open(output_file, 'w') as f:
    json.dump(final_results, f, indent=4)

print(f"\nResults consolidated and saved to: {output_file}")