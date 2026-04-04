import json
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from itertools import combinations
from collections import defaultdict

# --- CONFIGURATION ---
INPUT_FOLDER = "recommendations"  # Folder containing your JSON files
RESULTS_FOLDER = "rbo_analysis_results"  # Folder to save the output JSON
PERSISTENCE_P = 0.9  # RBO persistence (0.9 emphasizes the top of the list)

def parse_filename(filename):
    """
    Deduces metadata from filenames. 
    Expected format example: 'BPR_random_uniform_uni100_test.json'
    Adjust the split logic below based on your exact naming delimiter (e.g., '_').
    """
    # Remove extension
    name_only = os.path.splitext(filename)[0]
    parts = name_only.split('_')
    
    if len(parts) < 4:
        raise ValueError(f"Filename '{filename}' does not conform to expected format.")
    
    metadata = {
        'model':      parts[3],
        'split':      parts[0],
        'neg_sample': parts[1],
        'eval':       parts[2]
    }
    return metadata

def calculate_rbo(list1, list2, p=0.9):
    """
    Pure Python implementation of Rank-Biased Overlap (RBO).
    p: Persistence parameter. p=0.9 weights the top of the list heavily.
    """
    if not list1 or not list2:
        return 0.0
    
    # Ensure we are looking at the same length if they differ
    k = min(len(list1), len(list2))
    list1, list2 = list1[:k], list2[:k]
    
    set1, set2 = set(), set()
    sum_overlap = 0.0
    
    for i in range(k):
        set1.add(list1[i])
        set2.add(list2[i])
        
        # Intersection at depth d (d = i + 1)
        overlap = len(set1 & set2)
        agreement = overlap / (i + 1)
        sum_overlap += (p ** i) * agreement
        
    return (1 - p) * sum_overlap

def compute_mean_rbo(recs_A, recs_B, p=0.9):
    """Computes RBO similarity between two sets using the native function."""
    common_users = set(recs_A.keys()) & set(recs_B.keys())
    if not common_users: 
        return None
    
    rbo_scores = []
    for user_id in common_users:
        score = calculate_rbo(recs_A[user_id], recs_B[user_id], p=p)
        rbo_scores.append(score)
    
    return {
        'mean': round(np.mean(rbo_scores), 4),
        'std':  round(np.std(rbo_scores), 4),
        'count': len(rbo_scores)
    }

# def compute_mean_rbo(recs_A, recs_B, p=PERSISTENCE_P):
#     """Computes RBO similarity between two sets of recommendation lists."""
#     common_users = set(recs_A.keys()) & set(recs_B.keys())
#     if not common_users:
#         return None

#     rbo_scores = []
#     for user_id in common_users:
#         list_a = recs_A[user_id]
#         list_b = recs_B[user_id]
#         # Calculate RBO; p=0.9 means top-weighted
#         score = rbo.RankingSimilarity(list_a, list_b).rbo(p=p)
#         rbo_scores.append(score)

#     return {
#         'mean': round(np.mean(rbo_scores), 4),
#         'std':  round(np.std(rbo_scores), 4),
#         'count': len(rbo_scores)
#     }

def visualize_results(results_data):
    """Generates an aggregate bar chart comparing models across strategies."""
    plot_data = []
    for strategy, comparisons in results_data.items():
        for pair, stats in comparisons.items():
            plot_data.append({
                'Strategy': strategy,
                'Comparison': pair.replace('_vs_', ' & '),
                'Mean RBO': stats['mean'],
                'STD': stats['std']
            })
    
    df = pd.DataFrame(plot_data)
    if df.empty:
        print("No data available to visualize.")
        return

    plt.figure(figsize=(14, 7))  # Slightly wider for clarity
    sns.set_style("whitegrid")
    
    # Create the bar plot
    ax = sns.barplot(
        data=df, 
        x='Comparison', 
        y='Mean RBO', 
        hue='Strategy',
        palette="viridis", # Using a distinct palette to see strategy differences better
        edgecolor=".2"
    )
    
    # --- ZOOM LOGIC ---
    plt.ylim(0, 0.5)  # Zoomed into the 0.0 - 0.5 range
    # Adding more granular ticks (every 0.05) to help the eye track differences
    plt.yticks(np.arange(0, 0.55, 0.05)) 
    
    plt.title(f'Zoomed RBO Analysis: Model Similarity by Strategy (p={PERSISTENCE_P})', fontsize=15, pad=20)
    plt.ylabel('Similarity (RBO Score)', fontsize=12)
    plt.xlabel('Model Pairwise Comparison', fontsize=12)
    
    # Move legend to the side so it doesn't overlap the bars
    plt.legend(title='Experimental Strategy', bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)
    
    plt.tight_layout()
    
    viz_path = os.path.join(RESULTS_FOLDER, 'rbo_aggregate_viz_zoomed.png')
    plt.savefig(viz_path, dpi=300) # Higher DPI for clearer "zoomed" lines
    print(f"Visualization saved to: {viz_path}")

def main():
    strategy_groups = defaultdict(dict)
    
    # Load Files
    for filename in os.listdir(INPUT_FOLDER):
        if filename.endswith(".json"):
            meta = parse_filename(filename)
            strategy_key = (meta['split'], meta['neg_sample'], meta['eval'])
            with open(os.path.join(INPUT_FOLDER, filename), 'r') as f:
                strategy_groups[strategy_key][meta['model']] = json.load(f)

    # Compute RBO
    all_results = {}
    for strategy, models_dict in strategy_groups.items():
        strategy_name = "_".join(strategy)
        all_results[strategy_name] = {}
        
        for m1, m2 in combinations(models_dict.keys(), 2):
            res = compute_mean_rbo(models_dict[m1], models_dict[m2])
            if res:
                all_results[strategy_name][f"{m1}_vs_{m2}"] = res

    # Save and Visualize
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    with open(os.path.join(RESULTS_FOLDER, 'rbo_results.json'), 'w') as f:
        json.dump(all_results, f, indent=4)
        
    visualize_results(all_results)

if __name__ == "__main__":
    main()