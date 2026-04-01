import pandas as pd
import numpy as np
import json
import glob
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kendalltau
from itertools import combinations

# --- 1. Automated Data Loading ---
def load_all_results(folder_path="results/"):
    all_data = []
    file_pattern = os.path.join(folder_path, "*.json")
    
    files = glob.glob(file_pattern)
    if not files:
        print(f"No JSON files found in {folder_path}. Please check the path.")
        return pd.DataFrame()

    for file_path in files:
        with open(file_path, 'r') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                continue
            
            # Case A: K-Fold files - Averaging over folds
            if 'protocol' in data and 'kfold' in data['protocol']:
                protocol = data['protocol']
                for model_name, results in data['models'].items():
                    entry = {'Model': model_name, 'Protocol': protocol}
                    # Extract Recall, NDCG, and Hit from 'mean'
                    entry.update({k.upper(): v for k, v in results['mean'].items()})
                    all_data.append(entry)
            
            # Case B: Multi-model summary files (random_full, etc.)
            elif isinstance(data, dict) and any(m in data for m in ['BPR', 'NeuMF', 'LightGCN']):
                protocol = os.path.basename(file_path).replace('_results.json', '')
                for model_name, metrics in data.items():
                    entry = {'Model': model_name, 'Protocol': protocol}
                    entry.update({k.upper(): v for k, v in metrics.items()})
                    all_data.append(entry)
            
            # Case C: Standard single-model files
            elif 'model' in data:
                protocol = data['protocol']
                entry = {'Model': data['model'], 'Protocol': protocol}
                entry.update({k.upper(): v for k, v in data['metrics'].items()})
                all_data.append(entry)
                
    return pd.DataFrame(all_data)

# --- 2. Processing ---
df = load_all_results()
if df.empty:
    exit()

output_dir = "analysis_exports"
os.makedirs(output_dir, exist_ok=True)

target_metric = 'NDCG@10'
pivot_ndcg = df.pivot(index='Model', columns='Protocol', values=target_metric)
rank_df = pivot_ndcg.rank(ascending=False) 

# Kendall's Tau Matrix
protocols = rank_df.columns
tau_matrix = pd.DataFrame(1.0, index=protocols, columns=protocols)
for p1, p2 in combinations(protocols, 2):
    tau, _ = kendalltau(rank_df[p1], rank_df[p2])
    tau_matrix.at[p1, p2] = tau
    tau_matrix.at[p2, p1] = tau

# Rank Flip Identification
flip_records = []
for p1, p2 in combinations(protocols, 2):
    for m1, m2 in combinations(rank_df.index, 2):
        diff_x = pivot_ndcg.loc[m1, p1] - pivot_ndcg.loc[m2, p1]
        diff_y = pivot_ndcg.loc[m1, p2] - pivot_ndcg.loc[m2, p2]
        if np.sign(diff_x) != np.sign(diff_y) and not np.isclose(diff_x, diff_y):
            flip_records.append({
                'Protocol_X': p1, 'Protocol_Y': p2,
                'Model_A': m1, 'Model_B': m2,
                f'{target_metric}_Diff_X': round(diff_x, 4),
                f'{target_metric}_Diff_Y': round(diff_y, 4)
            })
flips_table = pd.DataFrame(flip_records)

# --- 3. Save Visualizations ---
plt.style.use('ggplot')

# Plot 1: Kendall's Tau Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(tau_matrix, annot=True, cmap='RdYlGn', center=0)
plt.title("Protocol Rank Stability (Kendall's τ)")
plt.savefig(f"{output_dir}/heatmap_kendall_tau.png", dpi=300, bbox_inches='tight')
plt.close()

# Plot 2: Rank Position (Bump Chart)
plt.figure(figsize=(12, 6))
for model in rank_df.index:
    plt.plot(protocols, rank_df.loc[model], marker='o', label=model, linewidth=3)
plt.gca().invert_yaxis()
plt.yticks([1, 2, 3])
plt.title("Model Rank Position Across Protocols")
plt.legend()
plt.xticks(rotation=30)
plt.savefig(f"{output_dir}/rank_positions.png", dpi=300, bbox_inches='tight')
plt.close()

# Plot 3: Absolute Performance Bar Chart
plt.figure(figsize=(12, 6))
df.pivot(index='Protocol', columns='Model', values=target_metric).plot(kind='bar')
plt.title(f"Absolute {target_metric} per Protocol")
plt.ylabel(target_metric)
plt.xticks(rotation=30)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.savefig(f"{output_dir}/performance_bars.png", dpi=300, bbox_inches='tight')
plt.close()

# --- 4. Export Statistics to Table/File ---
summary_file = f"{output_dir}/model_statistics_summary.txt"
with open(summary_file, 'w') as f:
    f.write("=== EXPERIMENT STATISTICAL SUMMARY ===\n\n")
    f.write("1. FULL METRIC TABLE\n")
    f.write(df.to_string(index=False))
    f.write("\n\n2. RANK FLIP EVIDENCE\n")
    if not flips_table.empty:
        f.write(flips_table.to_string(index=False))
    else:
        f.write("No rank flips detected across protocols.")
    f.write("\n\n3. KENDALL'S TAU MATRIX\n")
    f.write(tau_matrix.to_string())

# Save a CSV for easy use in LaTeX or Excel
df.to_csv(f"{output_dir}/all_model_metrics.csv", index=False)

print(f"Analysis complete. Files saved in the '{output_dir}' directory.")