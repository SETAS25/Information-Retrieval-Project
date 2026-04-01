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


def load_model_from_checkpoint(model_name, fold_id):
    """
    Load a true_kfold_fullranking checkpoint.
    Uses config_dict directly — no yaml config file needed,
    matching exactly how run_true_kfold_fullranking.py trained the model.
    """
    protocol_name  = f"true_kfold_fullranking_fold{fold_id}"
    checkpoint_dir = f"saved/{protocol_name}_{model_name}"
    dataset_name   = f"ml-1m_fold{fold_id}"

    checkpoint_files = glob.glob(f"{checkpoint_dir}/*.pth")
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoint in {checkpoint_dir}")

    # Must match config_dict in run_true_kfold_fullranking.py exactly
    config_dict = {
        "data_path":          "./dataset",
        "benchmark_filename": ["train", "valid", "test"],
        "load_col":           {"inter": ["user_id", "item_id", "rating", "timestamp"]},
        "eval_args": {
            "group_by": "user",
            "order":    "RO",
            "mode":     "full"
        },
        "metrics":          ["Recall", "NDCG", "Hit"],
        "topk":             [10],
        "valid_metric":     "NDCG@10",
        "epochs":           30,
        "train_batch_size": 2048,
        "eval_batch_size":  512,
        "learning_rate":    0.001,
        "seed":             42,
        "checkpoint_dir":   checkpoint_dir,
    }

    if model_name == "LightGCN":
        config_dict["n_layers"] = 3

    config = Config(
        model=model_name,
        dataset=dataset_name,
        config_dict=config_dict,
    )

    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    checkpoint_file = sorted(checkpoint_files)[-1]
    print(f"  Loading: {checkpoint_file}")

    checkpoint  = torch.load(checkpoint_file)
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
    topk   = 10
    models = ["BPR", "NeuMF", "LightGCN"]
    folds  = [1, 2, 3, 4, 5]

    done    = []
    skipped = []
    failed  = []

    for fold_id in folds:
        for model_name in models:
            protocol_name = f"true_kfold_fullranking_fold{fold_id}"
            output_path   = f"recommendations/{protocol_name}_{model_name}_top{topk}.json"

            print(f"\n{'='*60}")
            print(f"Model: {model_name} | Fold: {fold_id} | Protocol: {protocol_name}")
            print(f"{'='*60}")

            if os.path.exists(output_path):
                print(f"  Already exists — skipping")
                skipped.append(output_path)
                continue

            try:
                model, dataset, config = load_model_from_checkpoint(model_name, fold_id)
                recs = extract_top_k_recommendations(model, dataset, config, topk=topk)
                save_recommendations(recs, protocol_name, model_name, topk=topk)
                done.append(output_path)

            except FileNotFoundError as e:
                print(f"  WARNING: {e} — skipping")
                failed.append(str(e))
                continue

    # Summary
    print(f"\n{'='*60}")
    print(f"EXTRACTION SUMMARY")
    print(f"{'='*60}")
    print(f"  Done:    {len(done)}")
    print(f"  Skipped: {len(skipped)} (already existed)")
    print(f"  Failed:  {len(failed)} (missing checkpoint)")

    if failed:
        print("\nMissing checkpoints:")
        for f in failed:
            print(f"  {f}")

    print(f"\nFullranking recommendation files:")
    for f in sorted(glob.glob("recommendations/true_kfold_fullranking_*.json")):
        size_kb = os.path.getsize(f) / 1024
        print(f"  {f}  ({size_kb:.0f} KB)")