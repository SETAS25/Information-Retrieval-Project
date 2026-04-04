import pandas as pd
import numpy as np
import json
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns

def load_recommendation_results():
    """
    Automatically detects JSON files in the same directory as the script.
    """
    all_data = []
    
    # Get the directory where THIS script is located
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Find all result JSONs in that directory
    file_pattern = os.path.join(base_dir, "*_results.json")
    target_files = glob.glob(file_pattern)
    
    if not target_files:
        print(f"No result files found in: {base_dir}")
        return pd.DataFrame()

    for fname in target_files:
        basename = os.path.basename(fname)
        with open(fname, 'r') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                continue
        
        # Determine split and eval mode from filename or keys
        # Filename pattern: {split}_{sampling}_{eval}_results.json
        split = data.get('split_strategy', basename.split('_')[0])
        eval_mode = data.get('evaluation_mode', 'full' if '_full_' in basename else 'uni100')
        
        # Detect model data location
        models_data = {}
        if 'results' in data:
            models_data = data['results']
        elif 'models' in data:
            models_data = data['models']
        
        for model_name, metrics in models_data.items():
            row = {
                'Model': model_name,
                'Split': split,
                'Eval': eval_mode,
                'Protocol': f"{split}_{eval_mode}"
            }
            row.update({k.upper(): v for k, v in metrics.items()})
            all_data.append(row)

    return pd.DataFrame(all_data)

def plot_ranking_consistency(df, metrics=['NDCG@10', 'RECALL@10', 'HIT@10']):
    """ Generates a Bump Chart (Line Graph) of model ranks. """
    # Filter to ensure we have valid metrics
    available_metrics = [m for m in metrics if m in df.columns]
    
    fig, axes = plt.subplots(len(available_metrics), 1, figsize=(12, 6 * len(available_metrics)))
    if len(available_metrics) == 1: axes = [axes]

    # Ensure consistent order on X-axis
    df = df.sort_values(['Split', 'Eval'])

    for i, metric in enumerate(available_metrics):
        pivot_df = df.pivot(index='Model', columns='Protocol', values=metric)
        rank_df = pivot_df.rank(ascending=False, axis=0)
        
        for model in rank_df.index:
            axes[i].plot(rank_df.columns, rank_df.loc[model], marker='o', markersize=12, label=model, linewidth=4)
        
        axes[i].set_title(f"Ranking Consistency Across Strategies: {metric}", fontsize=16, fontweight='bold')
        axes[i].set_ylabel("Rank (1=Best)", fontsize=13)
        axes[i].invert_yaxis()
        axes[i].set_yticks([1, 2, 3])
        axes[i].set_ylim(3.5, 0.5)
        axes[i].legend(loc='upper right', frameon=True)
        axes[i].grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    output_path = os.path.join(os.path.dirname(__file__), 'ranking_consistency_lines.png')
    plt.savefig(output_path, dpi=300)
    print(f"Saved Ranking Chart to: {output_path}")

def plot_robustness_heatmap(df, metric='NDCG@10'):
    """ Generates a heatmap showing performance across the Hardness Gradient. """
    full_eval_df = df[df['Eval'] == 'full'].copy()
    if full_eval_df.empty: return

    robust_pivot = full_eval_df.pivot(index='Model', columns='Split', values=metric)
    
    # Sort columns by hardness
    hardness_order = ['random', 'kfold', 'temporal']
    cols = [c for c in hardness_order if c in robust_pivot.columns]
    robust_pivot = robust_pivot[cols]

    plt.figure(figsize=(10, 6))
    sns.heatmap(robust_pivot, annot=True, cmap="YlOrRd", fmt=".4f", annot_kws={"size": 12})
    plt.title(f"Robustness Heatmap: {metric} (Full Evaluation)", fontsize=15, fontweight='bold')
    plt.xlabel("Data Split Strategy", fontsize=12)
    plt.ylabel("Model Name", fontsize=12)

    output_path = os.path.join(os.path.dirname(__file__), 'robustness_heatmap_ndcg.png')
    plt.savefig(output_path, dpi=300)
    print(f"Saved Heatmap to: {output_path}")

if __name__ == "__main__":
    print("Searching for JSON files in the script's directory...")
    df_results = load_recommendation_results()
    
    if not df_results.empty:
        plot_ranking_consistency(df_results)
        plot_robustness_heatmap(df_results)
        print("\nProcess Complete. Graphs saved inside 'results_uni100_eval' folder.")
    else:
        print("Fatal Error: No data processed.")