import json
import os
import torch
from functools import partial
import scipy.sparse as sp

# Fix for PyTorch 2.6 breaking change
torch.load = partial(torch.load, weights_only=False)

# Fix for SciPy breaking change
if not hasattr(sp.dok_matrix, "_update"):
    sp.dok_matrix._update = sp.dok_matrix.update

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.dataset.dataset import Dataset
from recbole.utils import get_model, get_trainer, init_seed

Dataset._download = lambda self: None


def run(model_name, config_file, protocol_name):
    config = Config(
        model=model_name,
        dataset="ml-1m",
        config_file_list=[config_file]
    )

    # Save checkpoint to named folder for extract_recommendations.py
    checkpoint_dir = f"saved/{protocol_name}_{model_name}"
    config['checkpoint_dir'] = checkpoint_dir
    os.makedirs(checkpoint_dir, exist_ok=True)

    init_seed(config["seed"], config["reproducibility"])

    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    model_class = get_model(config["model"])
    model = model_class(config, train_data.dataset)

    print(f"\n{'=' * 60}")
    print(f"Running model:      {model_name}")
    print(f"Protocol:           {protocol_name}")
    print(f"Config:             {config_file}")
    print(f"Checkpoint saved:   {checkpoint_dir}/")
    print(f"{'=' * 60}")

    trainer_class = get_trainer(config["MODEL_TYPE"], config["model"])
    trainer = trainer_class(config, model)

    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, show_progress=True
    )

    test_result = trainer.evaluate(test_data)

    print("\nTest metrics:")
    for metric_name, value in sorted(test_result.items()):
        print(f"{metric_name:<12}: {value:.4f}")

    return {
        "best_valid_score":  float(best_valid_score),
        "best_valid_result": {k: float(v) for k, v in best_valid_result.items()},
        "test_result":       {k: float(v) for k, v in test_result.items()},
    }


def print_cutoff_summary(all_results):
    metrics = ["recall", "ndcg", "hit"]
    cutoffs = [5, 10, 20]

    for metric in metrics:
        print("\n" + "=" * 60)
        print(f"{metric.upper()} RANKING ACROSS CUTOFFS".center(60))
        print("=" * 60)

        for k in cutoffs:
            metric_key = f"{metric}@{k}"
            ranking = sorted(
                all_results.items(),
                key=lambda x: x[1]["test_result"].get(metric_key, float("-inf")),
                reverse=True
            )
            print(f"\nTop-{k}:")
            for rank, (model_name, result) in enumerate(ranking, start=1):
                score = result["test_result"].get(metric_key, None)
                if score is not None:
                    print(f"{rank}. {model_name:<10} {score:.4f}")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    # protocol_name becomes the checkpoint folder prefix
    # must match what extract_recommendations uses to find the checkpoint
    experiments = [
        ("BPR",      "config/brf_cutoff.yaml",   "cutoff_sweep"),
        ("NeuMF",    "config/neu_cutoff.yaml",    "cutoff_sweep"),
        ("LightGCN", "config/light_cutoff.yaml",  "cutoff_sweep"),
    ]

    all_results = {}

    for model_name, config_file, protocol_name in experiments:
        result = run(model_name, config_file, protocol_name)
        all_results[model_name] = result

    print_cutoff_summary(all_results)

    output_path = "results/cutoff_sweep_results.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to {output_path}")
    print("\nCheckpoints saved to:")
    for model_name, _, protocol_name in experiments:
        print(f"  saved/{protocol_name}_{model_name}/")