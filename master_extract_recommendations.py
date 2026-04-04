import torch
from functools import partial
import scipy.sparse as sp
import json
import os
import glob
import argparse

# Compatibility patches
torch.load = partial(torch.load, weights_only=False)
if not hasattr(sp.dok_matrix, '_update'):
    sp.dok_matrix._update = sp.dok_matrix.update

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.dataset.dataset import Dataset
from recbole.utils import get_model, init_seed

Dataset._download = lambda self: None

# ── Full experiment list (index matches SLURM array task ID) ──────────────────
ALL_EXPERIMENTS = []

for model, cfg in [
    ("BPR",      "config/brf_random_uni100.yaml"),
    ("NeuMF",    "config/neu_random_uni100.yaml"),
    ("LightGCN", "config/light_random_uni100.yaml"),
]:
    ALL_EXPERIMENTS.append(("random_uni100", model, "ml-1m", cfg))

# Index 0-2: Temporal × Uniform
# for model, cfg in [
#     ("BPR",      "config/brf_temporal_uniform.yaml"),
#     ("NeuMF",    "config/neu_temporal_uniform.yaml"),
#     ("LightGCN", "config/light_temporal_uniform.yaml"),
# ]:
#     ALL_EXPERIMENTS.append(("temporal_uniform", model, "ml-1m", cfg))

# # Index 3-5: Temporal × Popularity
# for model, cfg in [
#     ("BPR",      "config/brf_temporal_popularity.yaml"),
#     ("NeuMF",    "config/neu_temporal_popularity.yaml"),
#     ("LightGCN", "config/light_temporal_popularity.yaml"),
# ]:
#     ALL_EXPERIMENTS.append(("temporal_popularity", model, "ml-1m", cfg))

# # Index 6-20: K-Fold × Popularity (5 folds × 3 models)
# for fold in range(1, 6):
#     for model, cfg in [
#         ("BPR",      "config/brf_kfold_popularity.yaml"),
#         ("NeuMF",    "config/neu_kfold_popularity.yaml"),
#         ("LightGCN", "config/light_kfold_popularity.yaml"),
#     ]:
#         ALL_EXPERIMENTS.append((
#             f"kfold_popularity_fold{fold}",
#             model,
#             f"ml-1m_fold{fold}",
#             cfg
#         ))

# # Index 21-35: K-Fold × Uni100 (5 folds × 3 models)
# for fold in range(1, 6):
#     for model, cfg in [
#         ("BPR",      "config/brf_kfold_uni100.yaml"),
#         ("NeuMF",    "config/neu_kfold_uni100.yaml"),
#         ("LightGCN", "config/light_kfold_uni100.yaml"),
#     ]:
#         ALL_EXPERIMENTS.append((
#             f"kfold_uni100_fold{fold}",
#             model,
#             f"ml-1m_fold{fold}",
#             cfg
#         ))

# ─────────────────────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True,
                        help="SLURM array task ID (0-35)")
    return parser.parse_args()


def load_model_from_checkpoint(model_name, dataset_name, config_file, protocol_name):
    checkpoint_dir   = f"saved/{protocol_name}_{model_name}"
    checkpoint_files = glob.glob(f"{checkpoint_dir}/*.pth")

    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoint in {checkpoint_dir}")

    # Only kfold experiments use pre-split benchmark files
    is_kfold = "fold" in dataset_name   # ml-1m_fold1, ml-1m_fold2 etc.

    config_dict = {
        "data_path":      "./dataset",
        "load_col":       {"inter": ["user_id", "item_id", "rating", "timestamp"]},
        "checkpoint_dir": checkpoint_dir,
    }

    if is_kfold:
        config_dict["benchmark_filename"] = ["train", "valid", "test"]

    if model_name == "LightGCN":
        config_dict["n_layers"] = 3

    config = Config(
        model=model_name,
        dataset=dataset_name,
        config_file_list=[config_file],
        config_dict=config_dict,
    )

    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    checkpoint_file = sorted(checkpoint_files)[-1]
    print(f"  Loading: {checkpoint_file}")

    checkpoint  = torch.load(checkpoint_file, map_location='cpu')
    model_class = get_model(model_name)
    model       = model_class(config, train_data.dataset)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return model, dataset, config

def extract_top_k_recommendations(model, dataset, config, topk=10):
    user_num = dataset.user_num
    item_num = dataset.item_num
    device   = config["device"]

    model = model.to(device)
    recommendations = {}

    print(f"  Extracting top-{topk} recs for {user_num - 1} users...")

    with torch.no_grad():
        all_items = torch.arange(1, item_num).to(device)

        for user_id in range(1, user_num):
            user_tensor = torch.LongTensor([user_id]).to(device)
            interaction = {
                "user_id": user_tensor.repeat(item_num - 1),
                "item_id": all_items,
            }
            scores      = model.predict(interaction)
            _, topk_idx = torch.topk(scores, topk)
            recommendations[user_id] = all_items[topk_idx].cpu().tolist()

            if user_id % 1000 == 0:
                print(f"    {user_id}/{user_num - 1} users done")

    return recommendations


def save_recommendations(recommendations, protocol_name, model_name, topk=10):
    os.makedirs("recommendations", exist_ok=True)
    output_path = f"recommendations/{protocol_name}_{model_name}_top{topk}.json"
    with open(output_path, "w") as f:
        json.dump({str(k): v for k, v in recommendations.items()}, f)
    print(f"  Saved: {output_path}")
    return output_path


if __name__ == "__main__":
    args  = parse_args()
    topk  = 10

    # Look up this task's experiment
    protocol_name, model_name, dataset_name, config_file = ALL_EXPERIMENTS[args.task_id]
    output_path = f"recommendations/{protocol_name}_{model_name}_top{topk}.json"

    print(f"\n{'='*60}")
    print(f"Task ID:  {args.task_id}")
    print(f"Protocol: {protocol_name}")
    print(f"Model:    {model_name}")
    print(f"Dataset:  {dataset_name}")
    print(f"{'='*60}")

    if os.path.exists(output_path):
        print(f"Already exists — skipping: {output_path}")
        exit(0)

    model, dataset, config = load_model_from_checkpoint(
        model_name, dataset_name, config_file, protocol_name
    )
    recs = extract_top_k_recommendations(model, dataset, config, topk=topk)
    save_recommendations(recs, protocol_name, model_name, topk=topk)

    print(f"\nDone: {output_path}")