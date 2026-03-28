import json
import rbo
import numpy as np
import os
from itertools import combinations


def load_recommendations(protocol_name, model_name, topk=10):
    """Load recommendation lists from JSON."""
    path = f"recommendations/{protocol_name}_{model_name}_top{topk}.json"
    with open(path) as f:
        data = json.load(f)
    # Convert string keys back to int
    return {int(k): v for k, v in data.items()}


def compute_mean_rbo(recs_A, recs_B, p=0.9):
    """
    Compute mean RBO across all users between two protocols.

    recs_A: {user_id: [item_id_1, ..., item_id_K]}
    recs_B: {user_id: [item_id_1, ..., item_id_K]}
    p: persistence parameter (0.9 = top positions weighted heavily)
    """
    common_users = set(recs_A.keys()) & set(recs_B.keys())
    rbo_scores = []

    for user_id in common_users:
        list_a = recs_A[user_id]
        list_b = recs_B[user_id]
        score = rbo.RankingSimilarity(list_a, list_b).rbo(p=p)
        rbo_scores.append(score)

    return {
        'mean': round(np.mean(rbo_scores), 4),
        'std':  round(np.std(rbo_scores), 4),
        'min':  round(np.min(rbo_scores), 4),
        'max':  round(np.max(rbo_scores), 4),
    }


if __name__ == '__main__':
    # Define which protocols and models to compare
    protocols = ['random_uniform', 'random_popularity']  # add more as you get results
    models = ['BPR', 'NeuMF', 'LightGCN']

    # Step 1: Load all recommendation lists
    all_recs = {}
    for protocol in protocols:
        all_recs[protocol] = {}
        for model in models:
            try:
                all_recs[protocol][model] = load_recommendations(protocol, model)
                print(f"Loaded: {protocol} | {model}")
            except FileNotFoundError:
                print(f"Missing: {protocol} | {model} — skipping")

    # Step 2: Compare protocols pairwise per model
    print(f"\n{'='*65}")
    print(f"{'RBO ANALYSIS — ITEM-LEVEL RECOMMENDATION OVERLAP':^65}")
    print(f"{'='*65}")
    print(f"p=0.9 (top positions weighted heavily)")
    print(f"RBO=1.0 means identical lists, RBO=0.0 means no overlap")
    print(f"{'='*65}")

    results = {}

    for model in models:
        print(f"\n--- {model} ---")
        results[model] = {}

        for proto_A, proto_B in combinations(protocols, 2):
            if proto_A not in all_recs or proto_B not in all_recs:
                continue
            if model not in all_recs[proto_A] or model not in all_recs[proto_B]:
                continue

            rbo_result = compute_mean_rbo(
                all_recs[proto_A][model],
                all_recs[proto_B][model],
                p=0.9
            )

            comparison_key = f"{proto_A} vs {proto_B}"
            results[model][comparison_key] = rbo_result

            print(
                f"  {proto_A} vs {proto_B}:\n"
                f"    Mean RBO: {rbo_result['mean']:.4f} "
                f"± {rbo_result['std']:.4f}  "
                f"[min: {rbo_result['min']:.4f}, "
                f"max: {rbo_result['max']:.4f}]"
            )

    # Step 3: Save results
    os.makedirs('results', exist_ok=True)
    with open('results/rbo_analysis.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to results/rbo_analysis.json")