import torch
from functools import partial
import scipy.sparse as sp
import argparse
import json
import os

# Fix for PyTorch 2.6 breaking change
torch.load = partial(torch.load, weights_only=False)

# Fix for SciPy breaking change - restore _update on dok_matrix
if not hasattr(sp.dok_matrix, '_update'):
    sp.dok_matrix._update = sp.dok_matrix.update

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.dataset.dataset import Dataset
from recbole.utils import get_model, get_trainer, init_seed

Dataset._download = lambda self: None

# Maps model name -> config file prefix
CONFIG_PREFIX = {
    "BPR":      "brf",
    "NeuMF":    "neu",
    "LightGCN": "light",
}

MODELS = ["BPR", "NeuMF", "LightGCN"]

EXPERIMENT_SETS = {
    "temporal_uniform": {
        "split_strategy": "temporal",
        "split_policy": "leave-last-out",
        "negative_sampling": "uniform",
        "sample_num": 1,
        "dataset": "ml-1m",
        "epochs": 30,
        "seed": 42,
        "output_path": "results/temporal_uniform_results.json",
    },
    "temporal_popularity": {
        "split_strategy": "temporal",
        "split_policy": "leave-last-out",
        "negative_sampling": "popularity",
        "sample_num": 1,
        "alpha": 1.0,
        "dataset": "ml-1m",
        "epochs": 30,
        "seed": 42,
        "output_path": "results/temporal_popularity_results.json",
    },
}


def get_config_path(model_name, protocol_name):
    prefix = CONFIG_PREFIX[model_name]
    return f"config/{prefix}_{protocol_name}.yaml"


def run(model_name, protocol_name):
    config_file = get_config_path(model_name, protocol_name)

    config = Config(
        model=model_name,
        dataset='ml-1m',
        config_file_list=[config_file]
    )

    checkpoint_dir = f"saved/{protocol_name}_{model_name}"
    config['checkpoint_dir'] = checkpoint_dir
    os.makedirs(checkpoint_dir, exist_ok=True)

    init_seed(config['seed'], config['reproducibility'])

    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    model_class = get_model(config['model'])

    # GPU fix — explicitly move model and LightGCN adjacency matrix to device
    model = model_class(config, train_data.dataset).to(config['device'])
    if hasattr(model, 'norm_adj_matrix'):
        model.norm_adj_matrix = model.norm_adj_matrix.to(config['device'])

    print(f"\nModel: {config['model']}")
    print(f"Device: {config['device']}")
    print(model)

    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, show_progress=True
    )

    test_result = trainer.evaluate(test_data)

    print(f"\n{'='*50}")
    print(f"Model:              {model_name}")
    print(f"Protocol:           {protocol_name}")
    print(f"Config:             {config_file}")
    print(f"Checkpoint saved:   {checkpoint_dir}/")
    print(f"Best Val NDCG@10:   {best_valid_score:.4f}")
    print(f"Test Recall@10:     {test_result['recall@10']:.4f}")
    print(f"Test NDCG@10:       {test_result['ndcg@10']:.4f}")
    print(f"Test Hit@10:        {test_result['hit@10']:.4f}")
    print(f"{'='*50}\n")

    return test_result


def build_summary(metadata, all_results):
    summary = {
        key: value
        for key, value in metadata.items()
        if key != "output_path"
    }
    summary["results"] = {model: dict(result) for model, result in all_results.items()}
    summary["model_ranking"] = {
        f"by_{metric}": [
            model
            for model, _ in sorted(
                all_results.items(),
                key=lambda item: item[1][metric],
                reverse=True,
            )
        ]
        for metric in ("recall@10", "ndcg@10", "hit@10")
    }
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-set",
        choices=sorted(EXPERIMENT_SETS.keys()),
        required=True,
        help="Named experiment bundle to run.",
    )
    args = parser.parse_args()

    protocol_name  = args.experiment_set
    experiment_set = EXPERIMENT_SETS[protocol_name]

    all_results = {}
    for model_name in MODELS:
        print(f"\n{'#'*50}")
        print(f"  Running {model_name} | {protocol_name}")
        print(f"{'#'*50}")
        result = run(model_name, protocol_name)
        all_results[model_name] = result

    summary = build_summary(experiment_set, all_results)

    print("\n" + "="*60)
    print(f"{'FINAL RESULTS':^60}")
    print("="*60)
    print(f"{'Model':<12} {'Recall@10':>12} {'NDCG@10':>12} {'Hit@10':>12}")
    print("-"*60)
    for model, res in all_results.items():
        print(f"{model:<12} {res['recall@10']:>12.4f} {res['ndcg@10']:>12.4f} {res['hit@10']:>12.4f}")
    print("="*60)

    os.makedirs("results", exist_ok=True)
    with open(experiment_set["output_path"], 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {experiment_set['output_path']}")

    print("\nCheckpoints saved to:")
    for model_name in MODELS:
        print(f"  saved/{protocol_name}_{model_name}/")