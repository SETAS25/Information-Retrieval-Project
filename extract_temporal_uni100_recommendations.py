import glob
import json
import os
from functools import partial

import scipy.sparse as sp
import torch

# Compatibility patches
torch.load = partial(torch.load, weights_only=False)
if not hasattr(sp.dok_matrix, "_update"):
    sp.dok_matrix._update = sp.dok_matrix.update

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.dataset.dataset import Dataset
from recbole.data.interaction import Interaction
from recbole.utils import get_model, init_seed

Dataset._download = lambda self: None

TOPK = 10
PROTOCOL_NAME = "temporal_sampled_uni100"
EXPERIMENTS = [
    ("BPR", "config/brf_temporal_uni100.yaml"),
    ("NeuMF", "config/neu_temporal_uni100.yaml"),
    ("LightGCN", "config/light_temporal_uni100.yaml"),
]


def _is_temporal_uni100_checkpoint(checkpoint, model_name):
    config = checkpoint.get("config")
    if config is None:
        return False

    if config["model"] != model_name:
        return False

    eval_args = config["eval_args"]
    mode = eval_args.get("mode")
    if isinstance(mode, dict):
        valid_mode = mode.get("valid")
        test_mode = mode.get("test")
    else:
        valid_mode = test_mode = mode

    train_neg_sample_args = config["train_neg_sample_args"]

    return (
        eval_args.get("order") == "TO"
        and eval_args.get("group_by") == "user"
        and eval_args.get("split") == {"LS": "valid_and_test"}
        and valid_mode == "uni100"
        and test_mode == "uni100"
        and train_neg_sample_args.get("distribution") == "uniform"
        and train_neg_sample_args.get("sample_num") == 1
    )


def find_checkpoint(model_name):
    matches = []
    for checkpoint_path in sorted(glob.glob("saved/*.pth")):
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if _is_temporal_uni100_checkpoint(checkpoint, model_name):
            matches.append(checkpoint_path)

    if not matches:
        raise FileNotFoundError(
            f"No temporal uni100 checkpoint found for model '{model_name}' in saved/*.pth"
        )

    return matches[-1]


def load_model_from_checkpoint(model_name, config_file):
    checkpoint_path = find_checkpoint(model_name)
    print(f"  Loading checkpoint: {checkpoint_path}")

    config = Config(
        model=model_name,
        dataset="ml-1m",
        config_file_list=[config_file],
    )
    init_seed(config["seed"], config["reproducibility"])

    dataset = create_dataset(config)
    train_data, _, _ = data_preparation(config, dataset)

    checkpoint = torch.load(checkpoint_path, map_location=config["device"])

    model_class = get_model(model_name)
    model = model_class(config, train_data.dataset)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(config["device"])
    model.eval()

    return model, dataset, config, checkpoint_path


def extract_top_k_recommendations(model, dataset, config, topk=10):
    user_num = dataset.user_num
    item_num = dataset.item_num
    device = config["device"]
    recommendations = {}

    print(f"  Extracting top-{topk} recommendations for {user_num - 1} users...")

    with torch.no_grad():
        all_items = torch.arange(1, item_num, dtype=torch.long, device=device)

        for user_id in range(1, user_num):
            user_tensor = torch.full((item_num - 1,), user_id, dtype=torch.long, device=device)
            interaction = Interaction(
                {
                    "user_id": user_tensor,
                    "item_id": all_items,
                }
            ).to(device)

            scores = model.predict(interaction)
            _, topk_indices = torch.topk(scores, topk)
            topk_items = all_items[topk_indices].cpu().tolist()
            recommendations[str(user_id)] = topk_items

            if user_id % 1000 == 0:
                print(f"    {user_id}/{user_num - 1} users processed")

    return recommendations


def save_recommendations(recommendations, protocol_name, model_name, topk=10):
    os.makedirs("recommendations", exist_ok=True)
    output_path = f"recommendations/{protocol_name}_{model_name}_top{topk}.json"

    with open(output_path, "w", encoding="utf-8") as file_obj:
        json.dump(recommendations, file_obj)

    print(f"  Saved recommendations: {output_path}")
    return output_path


def load_protocol_metrics():
    results_path = f"results/{PROTOCOL_NAME}_results.json"
    if not os.path.exists(results_path):
        return {}

    with open(results_path, "r", encoding="utf-8") as file_obj:
        payload = json.load(file_obj)
    return payload.get("results", {})


def save_manifest(entries):
    manifest_path = "recommendations/temporal_sampled_uni100_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as file_obj:
        json.dump(entries, file_obj, indent=2)
    print(f"Saved manifest: {manifest_path}")
    return manifest_path


def main():
    protocol_metrics = load_protocol_metrics()
    manifest_entries = []

    for model_name, config_file in EXPERIMENTS:
        print(f"\n{'=' * 60}")
        print(f"Protocol: {PROTOCOL_NAME}")
        print(f"Model:    {model_name}")
        print(f"Config:   {config_file}")
        print(f"{'=' * 60}")

        model, dataset, config, checkpoint_path = load_model_from_checkpoint(
            model_name, config_file
        )
        recommendations = extract_top_k_recommendations(
            model, dataset, config, topk=TOPK
        )
        output_path = save_recommendations(
            recommendations, PROTOCOL_NAME, model_name, topk=TOPK
        )

        manifest_entries.append(
            {
                "protocol_name": PROTOCOL_NAME,
                "model_name": model_name,
                "config_file": config_file,
                "checkpoint_path": checkpoint_path,
                "output_path": output_path,
                "metrics": protocol_metrics.get(model_name, {}),
            }
        )

    save_manifest(manifest_entries)


if __name__ == "__main__":
    main()
