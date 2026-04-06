import pandas as pd
import numpy as np
import json
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns

def load_recommendation_results():
    all_data = []
    base_dir = os.path.dirname(os.path.abspath(__file__))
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
        
        # Consistent parsing for your filenames
        split = data.get('split_strategy', basename.split('_')[0])
        # Force detection of 'uni100' vs 'full' from filename
        eval_mode = 'uni100' if 'uni100' in basename else 'full'
        
        models_data = data.get('results', data.get('models', {}))
        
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

def plot_ranking_consistency(df, metric='HIT@10'):
    """ Bump Chart: Shows how ranks flip between Full and uni100. """
    plt.figure(figsize=(14, 8))
    
    # Create the X-axis labels: e.g., 'random (Full)', 'random (uni100)'
    df['Label'] = df['Split'] + "\n(" + df['Eval'] + ")"
    
    # Sort X-axis so Full and uni100 for the same split are adjacent
    sort_order = []
    for s in ['random', 'kfold', 'temporal']:
        sort_order.extend([f"{s}\n(full)", f"{s}\n(uni100)"])
    
    df['Label'] = pd.Categorical(df['Label'], categories=sort_order, ordered=True)
    pivot_df = df.pivot(index='Model', columns='Label', values=metric)
    rank_df = pivot_df.rank(ascending=False, axis=0)
    
    for model in rank_df.index:
        plt.plot(rank_df.columns, rank_df.loc[model], marker='o', markersize=12, label=model, linewidth=4)
    
    plt.title(f"Rank Consistency: Full Catalog vs. uni100 ({metric})", fontsize=16, fontweight='bold')
    plt.ylabel("Rank (1=Best)", fontsize=13)
    plt.gca().invert_yaxis()
    plt.yticks([1, 2, 3])
    plt.ylim(3.5, 0.5)
    plt.legend(loc='upper right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    output_path = os.path.join(os.path.dirname(__file__), 'rank_consistency_full_vs_uni_hit.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")

def plot_sampling_bias_heatmap(df, metric='HIT@10'):
    """ 
    Robustness Heatmap: Calculates the Inflation Ratio (uni100 / Full).
    A high value means the model is much 'weaker' in full catalog search.
    """
    # Pivot to get Eval modes as columns
    pivot = df.pivot_table(index=['Model', 'Split'], columns='Eval', values=metric)
    
    if 'full' not in pivot.columns or 'uni100' not in pivot.columns:
        print("Missing required Eval modes for Bias Heatmap.")
        return

    # Calculate Inflation Ratio
    pivot['Inflation_Ratio'] = pivot['uni100'] / pivot['full']
    
    # Reshape for heatmap: Index=Model, Columns=Split
    bias_df = pivot['Inflation_Ratio'].unstack()
    
    # Order by hardness
    cols = [c for c in ['random', 'kfold', 'temporal'] if c in bias_df.columns]
    bias_df = bias_df[cols]

    plt.figure(figsize=(10, 6))
    sns.heatmap(bias_df, annot=True, cmap="YlGnBu", fmt=".2f")
    plt.title(f"Sampling Bias: Performance Inflation Ratio (uni100 / Full) for HIT@10", fontsize=15, fontweight='bold')
    plt.xlabel("Data Split Strategy", fontsize=12)
    plt.ylabel("Model Name", fontsize=12)
    
    output_path = os.path.join(os.path.dirname(__file__), 'sampling_bias_heatmap_hit.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")

if __name__ == "__main__":
    df_results = load_recommendation_results()
    
    if not df_results.empty:
        # 1. Shows how ranks change when moving from Full to uni100
        plot_ranking_consistency(df_results)
        # 2. Shows how much the score is 'fake' (inflated) by sampling
        plot_sampling_bias_heatmap(df_results)
        print("\nAnalysis Complete.")