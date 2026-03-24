import argparse
import json
import statistics
from functools import partial
from pathlib import Path

import scipy.sparse as sp
import torch

# Fix for PyTorch 2.6 breaking change
torch.load = partial(torch.load, weights_only=False)

# Fix for SciPy breaking change - restore _update on dok_matrix
if not hasattr(sp.dok_matrix, "_update"):
    sp.dok_matrix._update = sp.dok_matrix.update

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.dataset.dataset import Dataset
from recbole.utils import get_model, get_trainer, init_seed

Dataset._download = lambda self: None


MODEL_CONFIGS = {
    "BPR": "config/brf_kfold_uniform.yaml",
    "NeuMF": "config/neu_kfold_uniform.yaml",
    "LightGCN": "config/light_kfold_uniform.yaml",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run user-stratified k-fold RecBole experiments with uniform negatives."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_CONFIGS.keys()),
        default=["BPR", "NeuMF", "LightGCN"],
        help="Models to run.",
    )
    parser.add_argument("--k", type=int, default=5, help="Number of folds to run.")
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=None,
        help="Specific fold ids to run. Defaults to all folds from 0 to k-1.",
    )
    parser.add_argument(
        "--dataset",
        default="ml-1m",
        help="RecBole dataset name.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed passed to RecBole and encoded into the summary.",
    )
    parser.add_argument(
        "--output-path",
        default="results/kfold_uniform_results.json",
        help="Where to write the aggregated JSON results.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch override, useful for quick feasibility checks.",
    )
    return parser.parse_args()


def get_fold_benchmark_names(fold_id):
    return [
        f"fold{fold_id}_train",
        f"fold{fold_id}_valid",
        f"fold{fold_id}_test",
    ]


def run_fold(model_name, config_file, dataset_name, fold_id, seed, epochs=None):
    benchmark_names = get_fold_benchmark_names(fold_id)
    benchmark_paths = [
        Path("dataset") / dataset_name / f"{dataset_name}.{name}.inter"
        for name in benchmark_names
    ]
    missing_paths = [str(path) for path in benchmark_paths if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(
            "Missing benchmark split files for fold "
            f"{fold_id}: {missing_paths}. Run scripts/build_kfold_splits.py first."
        )

    config_dict = {
        "dataset": dataset_name,
        "benchmark_filename": benchmark_names,
        "seed": seed,
        "save_dataset": False,
        "save_dataloaders": False,
    }
    if epochs is not None:
        config_dict["epochs"] = epochs

    config = Config(
        model=model_name,
        dataset=dataset_name,
        config_file_list=[config_file],
        config_dict=config_dict,
    )

    init_seed(config["seed"], config["reproducibility"])

    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    model_class = get_model(config["model"])
    model = model_class(config, train_data.dataset)
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)

    best_valid_score, _ = trainer.fit(train_data, valid_data, show_progress=True)
    test_result = trainer.evaluate(test_data)

    print(f"\n{'=' * 60}")
    print(f"Model:              {model_name}")
    print(f"Fold:               {fold_id}")
    print(f"Benchmark files:    {benchmark_names}")
    print(f"Best Val NDCG@10:   {best_valid_score:.4f}")
    print(f"Test Recall@10:     {test_result['recall@10']:.4f}")
    print(f"Test NDCG@10:       {test_result['ndcg@10']:.4f}")
    print(f"Test Hit@10:        {test_result['hit@10']:.4f}")
    print(f"{'=' * 60}\n")

    return {
        "fold": fold_id,
        "benchmark_filename": benchmark_names,
        "best_valid_ndcg@10": float(best_valid_score),
        "metrics": {key: float(value) for key, value in test_result.items()},
    }


def summarize_model_results(fold_results):
    metric_names = ("recall@10", "ndcg@10", "hit@10")
    summary = {
        "folds": fold_results,
        "mean": {},
        "std": {},
    }
    for metric in metric_names:
        values = [fold["metrics"][metric] for fold in fold_results]
        summary["mean"][metric] = float(statistics.mean(values))
        summary["std"][metric] = float(statistics.stdev(values)) if len(values) > 1 else 0.0
    valid_scores = [fold["best_valid_ndcg@10"] for fold in fold_results]
    summary["mean"]["best_valid_ndcg@10"] = float(statistics.mean(valid_scores))
    summary["std"]["best_valid_ndcg@10"] = (
        float(statistics.stdev(valid_scores)) if len(valid_scores) > 1 else 0.0
    )
    return summary


def main():
    args = parse_args()
    fold_ids = args.folds if args.folds is not None else list(range(args.k))
    if any(fold_id < 0 or fold_id >= args.k for fold_id in fold_ids):
        raise ValueError(f"--folds must be between 0 and {args.k - 1}.")

    results = {
        "protocol": "kfold_uniform",
        "dataset": args.dataset,
        "k": args.k,
        "folds_run": fold_ids,
        "negative_sampling": "uniform",
        "evaluation_mode": "full",
        "seed": args.seed,
        "models": {},
    }

    for model_name in args.models:
        config_file = MODEL_CONFIGS[model_name]
        fold_results = []
        for fold_id in fold_ids:
            print(f"\n{'#' * 60}")
            print(f"Running {model_name} fold {fold_id}")
            print(f"{'#' * 60}")
            fold_results.append(
                run_fold(
                    model_name,
                    config_file,
                    args.dataset,
                    fold_id,
                    args.seed,
                    args.epochs,
                )
            )
        results["models"][model_name] = summarize_model_results(fold_results)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
