import torch
from functools import partial
import scipy.sparse as sp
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


def run(model_name, config_file, protocol_name):
    config = Config(
        model=model_name,
        dataset='ml-1m',
        config_file_list=[config_file]
    )

    # Save checkpoint to a named folder so we know exactly which
    # protocol condition this checkpoint belongs to
    config['checkpoint_dir'] = f"saved/{protocol_name}_{model_name}"

    init_seed(config['seed'], config['reproducibility'])

    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    model_class = get_model(config['model'])
    model = model_class(config, train_data.dataset)
    print(f"\nModel: {config['model']}")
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
    print(f"Checkpoint saved:   saved/{protocol_name}_{model_name}/")
    print(f"Best Val NDCG@10:   {best_valid_score:.4f}")
    print(f"Test Recall@10:     {test_result['recall@10']:.4f}")
    print(f"Test NDCG@10:       {test_result['ndcg@10']:.4f}")
    print(f"Test Hit@10:        {test_result['hit@10']:.4f}")
    print(f"{'='*50}\n")

    return test_result


if __name__ == '__main__':
    # Each experiment is (model_name, config_file, protocol_name)
    # protocol_name becomes the checkpoint folder name — keep it descriptive
    experiments = [
        ('LightGCN', 'config/light_popular.yaml',  'popular'),
        ('LightGCN', 'config/light_full.yaml',  'full'),
        ('BPR', 'config/brf_full.yaml',  'full'),
        ('NeuMF', 'config/neu_full.yaml',  'full'),
    ]

    os.makedirs('results', exist_ok=True)
    all_results = {}

    for model_name, config_file, protocol_name in experiments:
        print(f"\n{'#'*50}")
        print(f"  Running {model_name} | {protocol_name}")
        print(f"{'#'*50}")
        result = run(model_name, config_file, protocol_name)
        all_results[model_name] = dict(result)

    # Print final comparison table
    print("\n" + "="*60)
    print(f"{'FINAL RESULTS':^60}")
    print("="*60)
    print(f"{'Model':<12} {'Recall@10':>12} {'NDCG@10':>12} {'Hit@10':>12}")
    print("-"*60)
    for model, res in all_results.items():
        print(f"{model:<12} {res['recall@10']:>12.4f} {res['ndcg@10']:>12.4f} {res['hit@10']:>12.4f}")
    print("="*60)

    # Save results to JSON
    with open('results/random_split_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print("\nResults saved to results/random_split_results.json")
    print("\nCheckpoints saved to:")
    for model_name, config_file, protocol_name in experiments:
        print(f"  saved/{protocol_name}_{model_name}/")