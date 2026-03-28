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


def load_model_from_checkpoint(model_name, config_file, protocol_name):
    """Load a trained model from its saved checkpoint."""

    config = Config(
        model=model_name,
        dataset='ml-1m',
        config_file_list=[config_file]
    )
    config['checkpoint_dir'] = f"saved/{protocol_name}_{model_name}"

    init_seed(config['seed'], config['reproducibility'])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # Find the checkpoint file
    checkpoint_dir = f"saved/{protocol_name}_{model_name}"
    checkpoint_files = glob.glob(f"{checkpoint_dir}/*.pth")

    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")

    # Load the most recent checkpoint
    checkpoint_file = sorted(checkpoint_files)[-1]
    print(f"Loading checkpoint: {checkpoint_file}")

    checkpoint = torch.load(checkpoint_file)

    # Rebuild model and load weights
    model_class = get_model(model_name)
    model = model_class(config, train_data.dataset)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()

    return model, dataset, config


def extract_top_k_recommendations(model, dataset, config, topk=10):
    """
    For every user, get their top-K recommended item IDs.
    Returns a dict: {user_id: [item_id_1, item_id_2, ..., item_id_K]}
    """
    user_num = dataset.user_num
    item_num = dataset.item_num
    device = config['device']

    model = model.to(device)
    recommendations = {}

    print(f"Extracting top-{topk} recommendations for {user_num - 1} users...")

    with torch.no_grad():
        # Process in batches for efficiency
        batch_size = 512
        all_items = torch.arange(1, item_num).to(device)

        for user_id in range(1, user_num):
            user_tensor = torch.LongTensor([user_id]).to(device)

            # Build interaction: this user paired with every item
            interaction = {
                'user_id': user_tensor.repeat(item_num - 1),
                'item_id': all_items
            }

            scores = model.predict(interaction)
            _, topk_indices = torch.topk(scores, topk)
            topk_items = all_items[topk_indices].cpu().tolist()

            recommendations[user_id] = topk_items

            if user_id % 500 == 0:
                print(f"  Processed {user_id}/{user_num - 1} users")

    return recommendations


def save_recommendations(recommendations, protocol_name, model_name, topk=10):
    """Save recommendation lists to JSON."""
    os.makedirs('recommendations', exist_ok=True)
    output_path = f"recommendations/{protocol_name}_{model_name}_top{topk}.json"

    # Convert int keys to strings for JSON
    recs_serializable = {str(k): v for k, v in recommendations.items()}

    with open(output_path, 'w') as f:
        json.dump(recs_serializable, f)

    print(f"Saved recommendations to {output_path}")
    return output_path


if __name__ == '__main__':
    experiments = [
        ('BPR',      'config/brf_full.yaml',         'full'),      # ← not 'random_full'
        ('BPR',      'config/brf_popular.yaml',       'popular'),   # ← not 'random_popular'
        ('NeuMF',    'config/neu_full.yaml',          'full'),
        ('NeuMF',    'config/neu_popular.yaml',       'popular'),
        ('LightGCN', 'config/light_full.yaml',        'full'),
        ('LightGCN', 'config/light_popular.yaml',     'popular'),
    ]

    for model_name, config_file, protocol_name in experiments:
        print(f"\n{'#'*50}")
        print(f"  Extracting recommendations: {model_name} | {protocol_name}")
        print(f"{'#'*50}")

        model, dataset, config = load_model_from_checkpoint(
            model_name, config_file, protocol_name
        )

        recommendations = extract_top_k_recommendations(
            model, dataset, config, topk=10
        )

        save_recommendations(recommendations, protocol_name, model_name, topk=10)