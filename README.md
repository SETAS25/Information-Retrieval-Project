# Information-Retrieval-Project

**Evaluation Protocol Sensitivity in Recommender Systems** — A study comparing three collaborative filtering models (**BPR-MF**, **NeuMF**, **LightGCN**) across different evaluation protocol choices to assess how data splitting, negative sampling, and ranking metrics affect model ranking.

---

## Overview

This project investigates how evaluation protocol choices affect the relative ranking of recommender system models. We evaluate three representative collaborative filtering models across a controlled grid of evaluation protocol variants (split strategy, negative sampling, and ranking metrics), while keeping the dataset and training conditions fixed.

**Research Question:**  
*To what extent do evaluation protocol choices change the relative ranking of recommender system models?*

**Dataset:** MovieLens-1M (6,041 users, 3,707 items, 1,000,209 interactions, 95.53% sparsity)

---

## Setup

### Windows
```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate

# 2. Install dependencies
pip install -r requirements.txt
```

### Mac/Linux
```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Evaluation Protocols

Protocols combine three dimensions:

| Dimension | Options |
|---|---|
| **Data Split Strategy** | `random` (80/10/10), `temporal` (leave-last-out), `kfold` (5-fold CV) |
| **Negative Sampling** | `uniform` (random), `popularity` (frequency-weighted), `full_ranking` (all negatives) |
| **Ranking Metrics** | Recall@10, NDCG@10, Hit@10 |

This creates **27 protocol variants** (3 × 3 × 3).

---

## Scripts

| Script | Purpose | Input | Output |
|---|---|---|---|
| **`aggregate_kfold_results.py`** | Aggregate per-fold k-fold results into single summary files per sampling strategy | Per-fold JSON in `results/kfold_*_individual_fold_results/` | `kfold_{uniform,popularity,fullranking}_results.json` |
| **`evaluation_analysis.py`** | Main analysis: compute Kendall's Tau rank correlation, detect rank flips, generate visualizations | Summary JSON files in `results/` | Charts and statistics in `analysis_output_full_eval_*` folders |
| **`compute_rbo.py`** | Compute Rank-Biased Overlap (RBO) similarity between protocol pairs | Recommendation lists in `recommendations/` | `rbo_analysis.json` and statistics |
| **`rbo_analysis.py`** | Full RBO analysis with visualization across all protocol-model combinations | Recommendation JSON files | `rbo_analysis_results/` with aggregate visualizations |
| **`rbo_analysis_persistence_variant.py`** | RBO analysis across varying persistence parameter p ∈ [0.1, 0.9] | Recommendation JSON files | `rbo_analysis_results_persistence_variant/` with trend plots |
| **`rank_internal_consistency_check.py`** | Check ranking consistency of RBO scores across k-fold folds | Fold-wise recommendation lists | Stability metrics (internal consistency) |

---

## Key Figures & Results

### Kendall's Tau Heatmap
Shows rank correlation between evaluation protocols. High values indicate similar model rankings across protocols; low values reveal rank flips.

**Location:** `analysis_output_full_eval_*/heatmap_kendall_tau.png`

| Metric | Figure |
|---|---|
| Recall@10 | Kendall's Tau correlation across all 9 protocols |
| NDCG@10 | Shows which protocol pairs produce similar rankings |
| Hit@10 | Identifies sources of ranking inconsistency |

### Rank Position Bump Chart
Visualizes how each model's rank position changes across protocols. Crossing lines indicate rank flips.

**Location:** `analysis_output_full_eval_*/rank_positions.png`

Shows:
- BPR-MF, NeuMF, LightGCN ranks across all 9 protocol variants
- Which protocols cause models to switch positions
- Overall ranking stability/instability per metric

### Performance Bar Charts
Absolute metric values (Recall@10, NDCG@10, Hit@10) grouped by protocol.

**Location:** `analysis_output_full_eval_*/performance_bars.png`

Displays:
- Per-model performance across all 9 protocols
- Which protocols yield highest/lowest absolute scores
- Performance variance across sampling strategies and split methods

### RBO Aggregate Visualization
Rank-Biased Overlap scores showing agreement between recommendation lists across protocol pairs.

**Location:** `rbo_analysis_results/rbo_aggregate_viz.png` and `rbo_aggregate_viz_zoomed.png`

Shows:
- Mean RBO across all users for each protocol pair
- Which protocols produce most/least similar recommendations
- Zoomed view highlighting key differences

### RBO Persistence Trend
RBO scores across persistence parameter values p ∈ [0.1, 0.9], showing how much top-K positions are weighted.

**Location:** `rbo_analysis_results_persistence_variant/rbo_persistence_trend.png`

Interpretation:
- p=0.9: Top positions weighted heavily → RBO emphasizes top recommendations
- p=0.1: Positions weighted uniformly → RBO emphasizes full list agreement
- Trends reveal if rank differences are concentrated at top-K or distributed across list

---

## Models

| Model | Paradigm | Reference |
|---|---|---|
| **BPR-MF** | Classical Matrix Factorization | Rendle et al. (2009) |
| **NeuMF** | Neural Collaborative Filtering | He et al. (2017) |
| **LightGCN** | Graph-based Collaborative Filtering | He et al. (2020) |

---

## References

- Rendle et al. (2009). BPR: Bayesian Personalized Ranking from Implicit Feedback. *UAI*.
- He et al. (2017). Neural Collaborative Filtering. *WWW*.
- He et al. (2020). LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. *SIGIR*.
- Meng et al. (2020). Exploring Data Splitting Strategies for the Evaluation of Recommendation Models. *RecSys*.
- Dallmann et al. (2021). A Case Study on Sampling Strategies for Evaluating Neural Sequential Item Recommendation. *RecSys*.
- Krichene & Rendle (2022). On Sampled Metrics for Item Recommendation. *TOIS*.
