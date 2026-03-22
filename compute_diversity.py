import torch
from functools import partial
import scipy.sparse as sp
import numpy as np
import json
import os

# Compatibility patches
torch.load = partial(torch.load, weights_only=False)
if not hasattr(sp.dok_matrix, '_update'):
    sp.dok_matrix._update = sp.dok_matrix.update

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.dataset.dataset import Dataset
from recbole.utils import get_model, get_trainer, init_seed

Dataset._download = lambda self: None


def compute_coverage(recommended_items, total_items):
    """
    Coverage = fraction of all catalogue items that appear
    in at least one user's top-K list.
    
    recommended_items: list of lists, one per user
    total_items: int, total number of items in catalogue
    """
    # Take the union of all recommended item sets
    all_recommended = set()
    for user_recs in recommended_items:
        all_recommended.update(user_recs.tolist())
    
    coverage = len(all_recommended) / total_items
    return coverage


def compute_gini(recommended_items, total_items):
    """
    Gini Index of recommendation frequency distribution.
    
    Intuition: sort items by how often they are recommended
    (ascending). If all items are recommended equally, the
    Lorenz curve is a diagonal line — Gini = 0. If one item
    is recommended to everyone and others never, Gini → 1.
    
    recommended_items: list of lists, one per user
    total_items: int, total number of items in catalogue
    """
    # Count how many times each item is recommended
    item_counts = np.zeros(total_items)
    for user_recs in recommended_items:
        for item in user_recs.tolist():
            item_counts[item] += 1
    
    # Sort counts in ascending order (required for Gini formula)
    sorted_counts = np.sort(item_counts)
    n = total_items
    
    # Standard Gini formula using the sorted frequency array
    # Gini = (2 * sum(i * x_i)) / (n * sum(x_i)) - (n+1)/n
    index = np.arange(1, n + 1)
    gini = (2 * np.sum(index * sorted_counts)) / (n * np.sum(sorted_counts)) - (n + 1) / n
    
    return gini


def get_recommendations(model, dataset, config, topk=10):
    """
    Extract top-K recommendation lists for all users.
    This is the key step — we need the raw ranked lists,
    not just the aggregated metrics.
    """
    model.eval()
    
    # Get all user IDs and item IDs
    user_num = dataset.user_num
    item_num = dataset.item_num
    
    all_recommendations = []
    
    with torch.no_grad():
        # Score all items for all users in batches
        for user_id in range(1, user_num):  # user_id 0 is padding
            user_tensor = torch.LongTensor([user_id]).to(config['device'])
            
            # Get scores for all items
            all_items = torch.arange(1, item_num).to(config['device'])
            
            # Build interaction dict for scoring
            interaction = {
                'user_id': user_tensor.repeat(item_num - 1),
                'item_id': all_items
            }
            
            scores = model.predict(interaction)
            
            # Get top-K item indices
            topk_scores, topk_indices = torch.topk(scores, topk)
            topk_items = all_items[topk_indices]
            
            all_recommendations.append(topk_items.cpu())
    
    return all_recommendations


def run_with_diversity(model_name, config_file, topk=10):
    config = Config(
        model=model_name,
        dataset='ml-1m',
        config_file_list=[config_file]
    )
    
    init_seed(config['seed'], config['reproducibility'])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    
    # Train the model
    model_class = get_model(config['model'])
    model = model_class(config, train_data.dataset).to(config['device'])
    
    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)
    trainer.fit(train_data, valid_data, show_progress=True)
    
    # Standard relevance evaluation
    test_result = trainer.evaluate(test_data)
    
    # Diversity evaluation — extract raw recommendation lists
    print(f"\nComputing diversity metrics for {model_name}...")
    recommendations = get_recommendations(model, dataset, config, topk=topk)
    
    total_items = dataset.item_num - 1  # subtract padding item
    coverage = compute_coverage(recommendations, total_items)
    gini = compute_gini(recommendations, total_items)
    
    print(f"Coverage@{topk}:  {coverage:.4f}")
    print(f"Gini Index:       {gini:.4f}")
    
    # Combine relevance + diversity results
    result = {
        'model': model_name,
        'relevance': dict(test_result),
        'diversity': {
            f'coverage@{topk}': round(coverage, 4),
            'gini_index': round(gini, 4)
        }
    }
    
    return result


if __name__ == '__main__':
    experiments = [
        ('BPR',      'config/brf_random.yaml'),
        ('NeuMF',    'config/neu_random.yaml'),
        ('LightGCN', 'config/light_random.yaml'),
    ]
    
    os.makedirs('results', exist_ok=True)
    all_results = {}
    
    for model_name, config_file in experiments:
        print(f"\n{'#'*50}\n  {model_name}\n{'#'*50}")
        result = run_with_diversity(model_name, config_file, topk=10)
        all_results[model_name] = result
    
    # Print summary table
    print(f"\n{'='*65}")
    print(f"{'FULL RESULTS':^65}")
    print(f"{'='*65}")
    print(f"{'Model':<12} {'NDCG@10':>10} {'Recall@10':>10} {'Coverage':>10} {'Gini':>10}")
    print(f"{'-'*65}")
    for model, res in all_results.items():
        print(
            f"{model:<12}"
            f"{res['relevance']['ndcg@10']:>10.4f}"
            f"{res['relevance']['recall@10']:>10.4f}"
            f"{res['diversity']['coverage@10']:>10.4f}"
            f"{res['diversity']['gini_index']:>10.4f}"
        )
    print(f"{'='*65}")
    
    # Save to JSON
    with open('results/diversity_metrics_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved to results/diversity_metrics_results.json")