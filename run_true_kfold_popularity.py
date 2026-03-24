import json
import os
import torch
from functools import partial
import scipy.sparse as sp

# Compatibility fixes
torch.load = partial(torch.load, weights_only=False)
if not hasattr(sp.dok_matrix, "_update"):
    sp.dok_matrix._update = sp.dok_matrix.update

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.dataset.dataset import Dataset
from recbole.utils import get_model, get_trainer, init_seed

Dataset._download = lambda self: None


def run_single_fold(model_name, dataset_name, extra_config=None):
    config_dict = {
        "data_path": "./dataset",
        "benchmark_filename": ["train", "valid", "test"],
        "load_col": {
            "inter": ["user_id", "item_id", "rating", "timestamp"]
        },
        "eval_args": {
            "group_by": "user",
            "order": "RO",
            "mode": "pop100"
        },
        "metrics": ["Recall", "NDCG", "Hit"],
        "topk": [10],
        "valid_metric": "NDCG@10",
        "epochs": 30,
        "train_batch_size": 2048,
        "eval_batch_size": 512,
        "learning_rate": 0.001,
        "seed": 42,
    }

    if extra_config:
        config_dict.update(extra_config)

    config = Config(
        model=model_name,
        dataset=dataset_name,
        config_dict=config_dict
    )

    init_seed(config["seed"], config["reproducibility"])

    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    model_class = get_model(config["model"])
    model = model_class(config, train_data.dataset)

    trainer_class = get_trainer(config["MODEL_TYPE"], config["model"])
    trainer = trainer_class(config, model)

    trainer.fit(train_data, valid_data, show_progress=True)
    test_result = trainer.evaluate(test_data)

    return {k: float(v) for k, v in test_result.items()}


def average_metrics(results):
    keys = results[0].keys()
    return {k: sum(r[k] for r in results) / len(results) for k in keys}


def run_model_across_folds(model_name, extra_config=None):
    fold_results = []

    for fold_idx in range(1, 6):
        dataset_name = f"ml-1m_fold{fold_idx}"
        print(f"\n{'='*60}")
        print(f"{model_name} | {dataset_name} | pop100")
        print(f"{'='*60}")

        result = run_single_fold(model_name, dataset_name, extra_config=extra_config)
        fold_results.append(result)

    return {
        "fold_results": fold_results,
        "avg_result": average_metrics(fold_results)
    }


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    experiments = [
        ("BPR", {}),
        ("NeuMF", {}),
        ("LightGCN", {"n_layers": 3}),
    ]

    all_results = {}

    for model_name, extra_config in experiments:
        all_results[model_name] = run_model_across_folds(model_name, extra_config)

    print("\n" + "=" * 60)
    print(f"{'TRUE 5-FOLD POPULARITY RESULTS':^60}")
    print("=" * 60)
    print(f"{'Model':<12} {'Recall@10':>12} {'NDCG@10':>12} {'Hit@10':>12}")
    print("-" * 60)

    for model_name, result in all_results.items():
        avg = result["avg_result"]
        print(f"{model_name:<12} {avg['recall@10']:>12.4f} {avg['ndcg@10']:>12.4f} {avg['hit@10']:>12.4f}")

    print("=" * 60)

    output_path = "results/true_kfold_popularity_results.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSaved to {output_path}")