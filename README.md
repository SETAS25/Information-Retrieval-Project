# Information-Retrieval-Project

Evaluation protocol study comparing three recommender models — **BPR**, **NeuMF**, and **LightGCN** — across different combinations of data splitting and negative sampling strategies, to assess how evaluation choices affect model ranking.

---

## Setup (Windows)

1. Create a virtual environment:
```powershell
python -m venv .venv
```

2. Activate the environment:
```powershell
.\.venv\Scripts\Activate
```

3. Install dependencies:
```powershell
pip install -r requirements.txt
```

---

## Evaluation Protocols

Each protocol is a combination of a **data split strategy** and a **negative sampling strategy**:

| Evaluation Metrics | Protocols adopted |
|---|---|
| Data Split Strategy | `random`, `temporal`, `kfold` |
| Negative Sampling Strategy | `uniform`, `popularity`, `full_ranking` |

---

## Scripts

### `aggregate_kfold_results.py`

Aggregates per-fold evaluation JSON files from k-fold cross-validation into a single summary file per sampling strategy. Must be run before `evaluation_analysis.py` if kfold summary files are not yet present.

**Input:** Per-fold result files in `results/kfold_{sampling}_individual_fold_results/`

**Output:** Summary JSON files written to the project root:
- `kfold_uniform_results.json`
- `kfold_popularity_results.json`
- `kfold_fullranking_results.json`

**Usage:**
```powershell
python aggregate_kfold_results.py
```

---

### `evaluation_analysis.py`

Main analysis script. Loads all 9 summary result files, computes Kendall's Tau rank correlation between protocols, detects rank flips, and produces charts and a summary report.

**Input:** Summary JSON files in `results/`, named using the convention:
```
{Data_split_strategy}_{Negative_sampling_strategy}_results.json
```

Each file must contain all 3 models. The script handles three JSON structures automatically:
- `data["results"][model]` — used by `random_*` and `temporal_*` files
- `data["models"][model]` — used by `kfold_*` files
- Flat `data[model]` — used by flat-format files (e.g. `random_full_ranking_results.json`)

**Output** (all saved in `analysis_exports/`):

| File | Description |
|---|---|
| `heatmap_kendall_tau.png` | Heatmap of Kendall's Tau between all protocol pairs |
| `rank_positions.png` | Bump chart of model rank position across protocols |
| `performance_bars.png` | Grouped bar chart of absolute NDCG@10 per protocol |
| `model_statistics_summary.txt` | Full metric table, rank flip evidence, Kendall's Tau matrix |
| `all_model_metrics.csv` | Full results table (suitable for LaTeX or Excel) |

**Usage:**
```powershell
python evaluation_analysis.py
```

---

### `compute_rbo.py`

Computes **Rank-Biased Overlap (RBO)** between top-10 recommendation lists generated under different protocols, measuring how similarly two protocols rank items for each user.

**Input:** Top-10 recommendation list files in `recommendations/`, named:
```
{protocol}_{model}_top10.json
```

**Output:** `results/rbo_analysis.json` and a formatted comparison table printed to stdout.

**Configuration:** Protocols and models are hardcoded at the bottom of the script. Edit `protocols` and `models` lists to match available recommendation files before running.

**Usage:**
```powershell
python compute_rbo.py
```

---

## Results Folder Structure

```
results/
├── random_uniform_results.json               # Summary files (used by evaluation_analysis.py)
├── random_popularity_results.json
├── random_full_ranking_results.json
├── temporal_uniform_results.json
├── temporal_popularity_results.json
├── kfold_uniform_results.json
├── kfold_popularity_results.json
├── kfold_fullranking_results.json
├── kfold_uniform_individual_fold_results/    # Per-fold files (used by aggregate_kfold_results.py)
├── kfold_popularity_individual_fold_results/
├── kfold_fullranking_individual_fold_results/
├── random_fullranking_individual_results/
└── random_popularity_individual_results/
```

---

## Typical Workflow

```
1. Run experiments to produce per-fold/per-model result files in results/
2. python aggregate_kfold_results.py    # Collapse kfold per-fold results into summaries
3. python evaluation_analysis.py        # Generate all analysis outputs in analysis_exports/
4. python compute_rbo.py                # (Optional) Compute RBO across protocols
```
