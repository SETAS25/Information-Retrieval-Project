# Evaluation Protocol Sensitivity in Recommender Systems

**Course:** DSAIT4050/Q3 — Information Retrieval, TU Delft  
**Group Project — Q3 2026**

---

## Overview

This project investigates how evaluation protocol choices affect the relative ranking of recommender system models. We evaluate three representative collaborative filtering models — **BPR-MF**, **NeuMF**, and **LightGCN** — across a controlled grid of evaluation protocol variants (split strategy, negative sampling, and ranking metrics), while keeping the dataset and training conditions fixed.

**Research Question:**  
*To what extent do evaluation protocol choices change the relative ranking of recommender system models when the dataset and training conditions are held constant?*

---

## Project Structure

```
Information-Retrieval-Project/
│
├── config/                         # YAML config files for each experiment
│   ├── bprmf_random.yaml           # BPR-MF with random split
│   ├── neumf_random.yaml           # NeuMF with random split
│   └── lightgcn_random.yaml        # LightGCN with random split
│
├── dataset/                        # Datasets (not committed to git)
│   └── ml-1m/
│       ├── ml-1m.inter             # Auto-downloaded by RecBole
│       ├── ml-1m.item
│       └── ml-1m.user
│
├── results/                        # Experiment outputs (JSON)
│   └── random_split_results.json
│
├── saved/                          # RecBole saved model checkpoints
│
├── run_experiment.py               # Main experiment runner
├── download_dataset.py             # Dataset download & verification script
├── requirements.txt                # All dependencies
└── README.md
```

---

## Setup Instructions

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd Information-Retrieval-Project
```

### 2. Create and Activate a Virtual Environment

**Mac/Linux:**
```bash
python3 -m venv recbole-env
source recbole-env/bin/activate
```

**Windows:**
```bash
python -m venv recbole-env
recbole-env\Scripts\activate
```

> ⚠️ Always make sure the venv is activated before running anything.  
> You should see `(recbole-env)` at the start of your terminal prompt.

### 3. Install PyTorch

PyTorch must be installed separately because the command differs per platform.  
Go to https://pytorch.org/get-started/locally/, select your OS and platform, and run the command it gives you.

For example on Mac (Apple Silicon):
```bash
pip install torch torchvision torchaudio
```

### 4. Install All Other Dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ **Do not upgrade NumPy to 2.0+** — the requirements.txt pins it to `<2.0` automatically.  
> **Do not downgrade SciPy** — the compatibility fix is handled in code directly.

### 5. Download the Dataset

RecBole automatically downloads a pre-processed version of MovieLens-1M. Just run:

```bash
python download_dataset.py
```

> ℹ️ **What happens under the hood:** RecBole will download 7 files (~0.01 GB) into `dataset/ml-1m/` automatically, including `ml-1m.inter`, `ml-1m.item`, and `ml-1m.user`. The script will then load and verify the dataset, printing the following:

Expected output:
```
Downloaded 0.01 GB: 100%|████████| 7/7
The number of users:    6041
The number of items:    3707
The number of inters:   1000209
Sparsity:               95.53%
```

---

## Running Experiments

### Run All Three Models (Baseline)

```bash
mkdir results
python run_experiment.py
```

This trains BPR-MF, NeuMF, and LightGCN sequentially using a random 80/10/10 split and uniform negative sampling. At the end you will see a comparison table:

```
============================================================
                      FINAL RESULTS
============================================================
Model        Recall@10      NDCG@10       Hit@10
------------------------------------------------------------
BPR             0.1601        0.2540        0.7313
NeuMF           0.1463        0.2275        0.7108
LightGCN        0.1285        0.2171        0.6689
============================================================
```

Results are also saved to `results/random_split_results.json`.

---

## Known Compatibility Fixes

This project uses RecBole 1.2.0, which was written before several breaking changes in its dependencies. The following patches are applied automatically at the top of `run_experiment.py` — **you do not need to do anything**, but here is what they fix and why:

| Fix | Cause | Solution |
|---|---|---|
| `torch.load(..., weights_only=False)` | PyTorch 2.6 changed the default of `weights_only` from `False` to `True`, breaking RecBole's checkpoint loading | Monkey-patch `torch.load` to always use `weights_only=False` |
| `sp.dok_matrix._update = sp.dok_matrix.update` | SciPy removed the private `_update` method from `dok_matrix`, which LightGCN calls internally | Restore `_update` as an alias to `update` |
| `numpy<2.0` | NumPy 2.0 removed `np.float_` and `np.int_` aliases that RecBole uses | Pinned in `requirements.txt` |
| `Dataset._download = lambda self: None` | RecBole's download method calls `torch.distributed.barrier()` which requires a multi-GPU setup | Replace download method with a no-op after files are already present |

> The pandas `ChainedAssignmentError` warnings you see during runs are also a compatibility issue inside RecBole's internals. They do **not** affect results and can be safely ignored.

---

## Experiment Protocol

### Models

| Model | Paradigm | Original Paper |
|---|---|---|
| BPR-MF | Classical Matrix Factorization | Rendle et al., 2009 |
| NeuMF | Neural Collaborative Filtering | He et al., 2017 |
| LightGCN | Graph-based Collaborative Filtering | He et al., 2020 |

### Protocol Variables (the research contribution)

| Dimension | Variant A | Variant B |
|---|---|---|
| **Split strategy** | Random (80/10/10) | Temporal (leave-last-out) |
| **Negative sampling** | Uniform random | Popularity-based |
| **Metrics** | NDCG@10 | Recall@10, Hit@10 |

### Dataset

| Property | Value |
|---|---|
| Dataset | MovieLens-1M |
| Users | 6,041 |
| Items | 3,707 |
| Interactions | 1,000,209 |
| Sparsity | 95.53% |

---

## Dependencies

| Package | Notes |
|---|---|
| Python | 3.13 |
| RecBole | 1.2.0 |
| PyTorch | 2.6+ — install separately via pytorch.org |
| NumPy | Pinned to `<2.0` in requirements.txt |
| SciPy | System default — do not downgrade, patched in code |
| kmeans-pytorch | Required by RecBole — included in requirements.txt |

---

## Authors

- Vedant Gandhi
- Leochand
- Uddhubuddhu
- Dibu Jaaneman

---

## References

- Rendle et al. (2009). BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI.
- He et al. (2017). Neural Collaborative Filtering. WWW.
- He et al. (2020). LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR.
- Meng et al. (2020). Exploring Data Splitting Strategies for the Evaluation of Recommendation Models. RecSys.
- Dallmann et al. (2021). A Case Study on Sampling Strategies for Evaluating Neural Sequential Item Recommendation. RecSys.
- Krichene & Rendle (2022). On Sampled Metrics for Item Recommendation. TOIS.