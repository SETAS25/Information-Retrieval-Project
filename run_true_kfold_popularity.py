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
                        choices=["BPR", "NeuMF", "LightGCN"])
    parser.add_argument("--fold",  type=int, required=True,
                        choices=[1, 2, 3, 4, 5])
    return parser.parse_args()


def run_single_fold(model_name, fold_id, extra_config=None):
    dataset_name   = f"ml-1m_fold{fold_id}"
    protocol_name  = f"true_kfold_popularity_fold{fold_id}"
    checkpoint_dir = f"saved/{protocol_name}_{model_name}"
    os.makedirs(checkpoint_dir, exist_ok=True)

    config_dict = {
        "data_path": "./dataset",
        "use_gpu": True,                   # Explicitly enable GP
        "state": "INFO",                  # Reduce log clutter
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
        "checkpoint_dir": checkpoint_dir,
    }

    if extra_config:
        config_dict.update(extra_config)

    config = Config(model=model_name, dataset=dataset_name, config_dict=config_dict)
    init_seed(config["seed"], config["reproducibility"])

    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # INITIALIZATION FIX
    model_class = get_model(config["model"])
    model = model_class(config, train_data.dataset).to(config['device']) # Force move to GPU here
    
    # Ensure the adjacency matrix specifically is moved (Fix for LightGCN)
    if hasattr(model, 'norm_adj_matrix'):
        model.norm_adj_matrix = model.norm_adj_matrix.to(config['device'])

    trainer_class = get_trainer(config["MODEL_TYPE"], config["model"])
    trainer = trainer_class(config, model)

    trainer.fit(train_data, valid_data, show_progress=True)
    test_result = trainer.evaluate(test_data)

    print(f"\n{'='*60}")
    print(f"Model:      {model_name}")
    print(f"Fold:       {fold_id}")
    print(f"Dataset:    {dataset_name}")
    print(f"Checkpoint: {checkpoint_dir}/")
    for k, v in sorted(test_result.items()):
        print(f"{k:<12}: {float(v):.4f}")
    print(f"{'='*60}\n")

    return {k: float(v) for k, v in test_result.items()}


if __name__ == "__main__":
    args = parse_args()

    extra_config = {"n_layers": 3} if args.model == "LightGCN" else {}

    result = run_single_fold(args.model, args.fold, extra_config=extra_config)

    os.makedirs("results", exist_ok=True)
    output = {
        "model":    args.model,
        "fold":     args.fold,
        "dataset":  f"ml-1m_fold{args.fold}",
        "protocol": "true_kfold_popularity",
        "metrics":  result
    }

    output_path = f"results/true_kfold_popularity_{args.model}_fold{args.fold}_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Saved to {output_path}")