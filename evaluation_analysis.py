import pandas as pd
import numpy as np
import json
import glob
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kendalltau
from itertools import combinations

# --- 1. Automated Data Loading & Aggregation ---
def load_all_results(folder_path="results/"):
    all_data = []
    # Automatically grab all JSON files in the folder
    file_pattern = os.path.join(folder_path, "*.json")
    
    for file_path in glob.glob(file_pattern):
        with open(file_path, 'r') as f:
            data = json.load(f)
            
            # Case A: K-Fold files (e.g., kfold_uniform_results.json)
            # We average the metrics across all folds
            if 'protocol' in data and 'kfold' in data['protocol']:
                protocol = data['protocol']
                for model_name, results in data['models'].items():
                    entry = {'Model': model_name, 'Protocol': protocol}
                    # Averaging over folds
                    entry.update({k.upper(): v for k, v in results['mean'].items()})
                    all_data.append(entry)
            
            # Case B: Multi-model summary files (e.g., random_full_results.json)
            elif isinstance(data, dict) and any(m in data for m in ['BPR', 'NeuMF', 'LightGCN']):
                protocol = os.path.basename(file_path).replace('_results.json', '')
                for model_name, metrics in data.items():
                    entry = {'Model': model_name, 'Protocol': protocol}
                    entry.update({k.upper(): v for k, v in metrics.items()})
                    all_data.append(entry)
            
            # Case C: Standard single-model files (e.g., full_BPR_results.json)
            elif 'model' in data:
                # Construct protocol name from the 'protocol' key
                protocol = data['protocol']
                entry = {'Model': data['model'], 'Protocol': protocol}
                entry.update({k.upper(): v for k, v in data['metrics'].items()})
                all_data.append(entry)
                
    return pd.DataFrame(all_data)

# Load data and prep Rank Dataframe (based on NDCG@10)
df = load_all_results()
# Standardizing column names for easy access
target_metric = 'NDCG@10'
pivot_ndcg = df.pivot(index='Model', columns='Protocol', values=target_metric)
rank_df = pivot_ndcg.rank(ascending=False) # 1 = Best

# --- 2. Kendall's Tau Analysis (Requirement 5.1) ---
protocols = rank_df.columns
tau_matrix = pd.DataFrame(index=protocols, columns=protocols, dtype=float)

for p1, p2 in combinations(protocols, 2):
    tau, _ = kendalltau(rank_df[p1], rank_df[p2])
    tau_matrix.loc[p1, p2] = tau
    tau_matrix.loc[p2, p1] = tau
np.fill_diagonal(tau_matrix.values, 1.0)

# --- 3. Rank Flip Identification (Requirement 5.2) ---
flip_records = []
for p1, p2 in combinations(protocols, 2):
    models = rank_df.index
    for m1, m2 in combinations(models, 2):
        # Difference in performance for Model A vs Model B in Protocol 1 vs 2
        diff1 = pivot_ndcg.loc[m1, p1] - pivot_ndcg.loc[m2, p1]
        diff2 = pivot_ndcg.loc[m1, p2] - pivot_ndcg.loc[m2, p2]
        
        # If the signs differ, the models flipped ranks
        if np.sign(diff1) != np.sign(diff2) and not np.isclose(diff1, diff2):
            flip_records.append({
                'Protocol_X': p1, 
                'Protocol_Y': p2,
                'Model_A': m1, 
                'Model_B': m2,
                f'{target_metric}_Diff_X': round(diff1, 4),
                f'{target_metric}_Diff_Y': round(diff2, 4)
            })
flips_table = pd.DataFrame(flip_records)

# --- 4. Visualizations (Requirement 5.3) ---
plt.style.use('seaborn-v0_8-whitegrid')
fig, axes = plt.subplots(3, 1, figsize=(12, 22))

# A. Kendall's Tau Heatmap (Green = Stable, Red = Flip)
sns.heatmap(tau_matrix, annot=True, cmap='RdYlGn', center=0, ax=axes[0])
axes[0].set_title("5.1 Protocol Rank Stability (Kendall's τ)", fontsize=15)

# B. Rank Position Plot (Crossing Lines = Flips)
for model in rank_df.index:
    axes[1].plot(protocols, rank_df.loc[model], marker='o', label=model, linewidth=4, alpha=0.8)
axes[1].invert_yaxis()
axes[1].set_yticks([1, 2, 3])
axes[1].set_ylabel("Rank (1st is Top)")
axes[1].set_title("5.3 Model Rank Stability Across Protocols", fontsize=15)
axes[1].legend(title="Models")

# C. Absolute Performance Bar Chart
df_melted = df.melt(id_vars=['Model', 'Protocol'], value_vars=[target_metric])
sns.barplot(data=df_melted, x='Protocol', y='value', hue='Model', ax=axes[2])
axes[2].set_title(f"5.3 Absolute {target_metric} Sensitivity", fontsize=15)
axes[2].set_ylabel(target_metric)
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Export Flip Table for the paper
print("--- RANK FLIP EVIDENCE TABLE ---")
print(flips_table.to_string(index=False))