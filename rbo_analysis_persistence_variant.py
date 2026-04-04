import json
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from itertools import combinations
from collections import defaultdict

# --- CONFIGURATION ---
INPUT_FOLDER = "recommendations"
RESULTS_FOLDER = "rbo_analysis_results_persistence_variant"
P_VALUES = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]  # Range of persistence values to analyze

def parse_filename(filename):
    name_only = os.path.splitext(filename)[0]
    parts = name_only.split('_')
    # Based on your current metadata mapping:
    return {
        'model':      parts[3],
        'split':      parts[0],
        'neg_sample': parts[1],
        'eval':       parts[2]
    }

def calculate_rbo(list1, list2, p):
    if not list1 or not list2:
        return 0.0
    k = min(len(list1), len(list2))
    list1, list2 = list1[:k], list2[:k]
    set1, set2 = set(), set()
    sum_overlap = 0.0
    for i in range(k):
        set1.add(list1[i])
        set2.add(list2[i])
        overlap = len(set1 & set2)
        agreement = overlap / (i + 1)
        sum_overlap += (p ** i) * agreement
    return (1 - p) * sum_overlap

def visualize_persistence_trends(all_p_results):
    """Generates a line plot showing RBO trends across p-values."""
    df = pd.DataFrame(all_p_results)
    
    plt.figure(figsize=(12, 7))
    sns.set_style("whitegrid")
    
    # We plot one line per (Strategy + Model Comparison)
    # To keep it readable, we'll use hue for Strategy and style for Model Pair
    ax = sns.lineplot(
        data=df, 
        x='Persistence (p)', 
        y='Mean RBO', 
        hue='Strategy', 
        style='Comparison',
        markers=True, 
        dashes=False,
        linewidth=2.5
    )
    
    plt.gca().invert_xaxis() # 0.9 on left, 0.4 on right as requested
    plt.title('RBO Sensitivity to Persistence (p)', fontsize=15)
    plt.ylabel('Mean RBO Score')
    plt.xlabel('Persistence Parameter (p) -> lower values weight the whole list more')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    plt.savefig(os.path.join(RESULTS_FOLDER, 'rbo_persistence_trend.png'), dpi=300)
    print(f"Persistence trend graph saved to {RESULTS_FOLDER}")

def main():
    strategy_groups = defaultdict(dict)
    for filename in os.listdir(INPUT_FOLDER):
        if filename.endswith(".json"):
            meta = parse_filename(filename)
            strategy_key = f"{meta['split']}_{meta['neg_sample']}_{meta['eval']}"
            with open(os.path.join(INPUT_FOLDER, filename), 'r') as f:
                strategy_groups[strategy_key][meta['model']] = json.load(f)

    plot_rows = []
    
    print("Computing RBO across different persistence values...")
    for p in P_VALUES:
        for strategy, models_dict in strategy_groups.items():
            model_names = list(models_dict.keys())
            for m1, m2 in combinations(model_names, 2):
                recs_A, recs_B = models_dict[m1], models_dict[m2]
                common_users = set(recs_A.keys()) & set(recs_B.keys())
                
                scores = [calculate_rbo(recs_A[u], recs_B[u], p) for u in common_users]
                mean_score = np.mean(scores)
                
                plot_rows.append({
                    'Persistence (p)': p,
                    'Strategy': strategy,
                    'Comparison': f"{m1} & {m2}",
                    'Mean RBO': mean_score
                })

    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    visualize_persistence_trends(plot_rows)

if __name__ == "__main__":
    main()