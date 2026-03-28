import json
import os
import argparse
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        choices=["BPR", "NeuMF", "LightGCN"],
                        help="Model to run")
    parser.add_argument("--fold", type=int, required=True,
                        choices=[1, 2, 3, 4, 5],
                        help="Fold index (1-5)")
    return parser.parse_args()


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
            "mode": "pop100"       # ← only difference from fullranking version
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


if __name__ == "__main__":
    args = parse_args()

    extra_config = {"n_layers": 3} if args.model == "LightGCN" else {}

    dataset_name = f"ml-1m_fold{args.fold}"

    print(f"\n{'='*60}")
    print(f"Model: {args.model} | Dataset: {dataset_name} | Mode: pop100")
    print(f"{'='*60}")

    result = run_single_fold(args.model, dataset_name, extra_config=extra_config)

    print(f"\n{'='*60}")
    print(f"Results for {args.model} fold {args.fold}:")
    for metric, value in result.items():
        print(f"  {metric}: {value:.4f}")
    print(f"{'='*60}")

    os.makedirs("results", exist_ok=True)
    output = {
        "model": args.model,
        "fold": args.fold,
        "dataset": dataset_name,
        "mode": "pop100",
        "metrics": result
    }

    output_path = f"results/true_kfold_pop100_{args.model}_fold{args.fold}_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved to {output_path}")