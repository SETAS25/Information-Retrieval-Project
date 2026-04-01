import torch
from functools import partial
import scipy.sparse as sp
import json
import os
import glob

# Compatibility patches
torch.load = partial(torch.load, weights_only=False)
if not hasattr(sp.dok_matrix, '_update'):
    sp.dok_matrix._update = sp.dok_matrix.update

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.dataset.dataset import Dataset
from recbole.utils import get_model, init_seed

Dataset._download = lambda self: None

# 5 folds × 3 models = 15 extraction jobs
KFOLD_EXPERIMENTS = [
    (model, fold)
    for model in ["BPR", "NeuMF", "LightGCN"]
    for fold in [1, 2, 3, 4, 5]
]

# Config file per model
MODEL_CONFIGS = {
    "BPR":      "config/brf_kfold_uniform.yaml",
    "NeuMF":    "config/neu_kfold_uniform.yaml",
    "LightGCN": "config/light_kfold_uniform.yaml",
}


def load_model_from_checkpoint(model_name, fold_id):
    """Load trained model from kfold checkpoint."""
    config_file    = MODEL_CONFIGS[model_name]
    protocol_name  = f"kfold_uniform_fold{fold_id}"
    checkpoint_dir = f"saved/{protocol_name}_{model_name}"
    dataset_name   = f"ml-1m_fold{fold_id}"

    config_dict = {
        "data_path": "./dataset",
        "benchmark_filename": ["train", "valid", "test"],
        "load_col": {
            "inter": ["user_id", "item_id", "rating", "timestamp"]
        },
        "checkpoint_dir": checkpoint_dir,
    }

    # LightGCN needs n_layers
    if model_name == "LightGCN":
        config_dict["n_layers"] = 3

    config = Config(
        model=model_name,
        dataset=dataset_name,
        config_file_list=[config_file],
        config_dict=config_dict,
    )

    init_seed(config['seed'], config['reproducibility'])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # Find checkpoint
    checkpoint_files = glob.glob(f"{checkpoint_dir}/*.pth")
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")

    checkpoint_file = sorted(checkpoint_files)[-1]
    print(f"  Loading: {checkpoint_file}")

    checkpoint  = torch.load(checkpoint_file)
    model_class = get_model(model_name)
    model       = model_class(config, train_data.dataset)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()

    return model, dataset, config


def extract_top_k_recommendations(model, dataset, config, topk=10):
    """Extract top-K item IDs for every user."""
    user_num = dataset.user_num
    item_num = dataset.item_num
    device   = config['device']

    model = model.to(device)
    recommendations = {}

    print(f"  Extracting top-{topk} recs for {user_num - 1} users...")

    with torch.no_grad():
        all_items = torch.arange(1, item_num).to(device)

        for user_id in range(1, user_num):
            user_tensor = torch.LongTensor([user_id]).to(device)

            interaction = {
                'user_id': user_tensor.repeat(item_num - 1),
                'item_id': all_items
            }

            scores      = model.predict(interaction)
            _, topk_idx = torch.topk(scores, topk)
            recommendations[user_id] = all_items[topk_idx].cpu().tolist()

            if user_id % 1000 == 0:
                print(f"    {user_id}/{user_num - 1} users done")

    return recommendations


def save_recommendations(recommendations, protocol_name, model_name, topk=10):
    """Save recommendation lists to JSON."""
    os.makedirs('recommendations', exist_ok=True)
    output_path = f"recommendations/{protocol_name}_{model_name}_top{topk}.json"

    with open(output_path, 'w') as f:
        json.dump({str(k): v for k, v in recommendations.items()}, f)

    print(f"  Saved: {output_path}")
    return output_path


if __name__ == '__main__':
    topk = 10

    print(f"Extracting recommendations for {len(KFOLD_EXPERIMENTS)} kfold checkpoints...")

    for model_name, fold_id in KFOLD_EXPERIMENTS:
        protocol_name = f"kfold_uniform_fold{fold_id}"
        output_path   = f"recommendations/{protocol_name}_{model_name}_top{topk}.json"

        print(f"\n{'='*60}")
        print(f"Model: {model_name} | Fold: {fold_id} | Protocol: {protocol_name}")
        print(f"{'='*60}")

        # Skip if already done
        if os.path.exists(output_path):
            print(f"  Already exists — skipping")
            continue

        try:
            model, dataset, config = load_model_from_checkpoint(model_name, fold_id)
            recommendations = extract_top_k_recommendations(model, dataset, config, topk=topk)
            save_recommendations(recommendations, protocol_name, model_name, topk=topk)

        except FileNotFoundError as e:
            print(f"  WARNING: {e} — skipping")
            continue

    # Summary
    print(f"\n{'='*60}")
    print("Extraction complete!")
    print(f"{'='*60}")
    kfold_files = sorted(glob.glob("recommendations/kfold_uniform_fold*_top10.json"))
    print(f"\nKfold recommendation files ({len(kfold_files)}/15):")
    for f in kfold_files:
        size_mb = os.path.getsize(f) / 1024 / 1024
        print(f"  {f}  ({size_mb:.1f} MB)")