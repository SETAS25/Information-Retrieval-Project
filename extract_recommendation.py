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

# Must match EXPERIMENT_SETS in run_experiment_v2.py exactly
EXPERIMENT_SETS = {
    "random_uniform": [
        ("BPR",      "config/brf_random.yaml"),
        ("NeuMF",    "config/neu_random.yaml"),
        ("LightGCN", "config/light_random.yaml"),
    ],
    "temporal_uniform": [
        ("BPR",      "config/brf_temporal_uniform.yaml"),
        ("NeuMF",    "config/neu_temporal_uniform.yaml"),
        ("LightGCN", "config/light_temporal_uniform.yaml"),
    ],
    "temporal_sampled_uni100": [
        ("BPR",      "config/brf_temporal_uni100.yaml"),
        ("NeuMF",    "config/neu_temporal_uni100.yaml"),
        ("LightGCN", "config/light_temporal_uni100.yaml"),
    ],
    "temporal_popularity": [
        ("BPR",      "config/brf_temporal_popularity.yaml"),
        ("NeuMF",    "config/neu_temporal_popularity.yaml"),
        ("LightGCN", "config/light_temporal_popularity.yaml"),
    ],
}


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

    # Find checkpoint
    checkpoint_dir = f"saved/{protocol_name}_{model_name}"
    checkpoint_files = glob.glob(f"{checkpoint_dir}/*.pth")

    if not checkpoint_files:
        raise FileNotFoundError(
            f"No checkpoint found in {checkpoint_dir}. "
            f"Make sure run_experiment_v2.py completed for '{protocol_name}'."
        )

    # Load most recent checkpoint
    checkpoint_file = sorted(checkpoint_files)[-1]
    print(f"  Loading: {checkpoint_file}")

    checkpoint = torch.load(checkpoint_file)

    model_class = get_model(model_name)
    model = model_class(config, train_data.dataset)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()

    return model, dataset, config


def extract_top_k_recommendations(model, dataset, config, topk=10):
    """
    For every user extract their top-K recommended item IDs.
    Returns {user_id: [item_id_1, ..., item_id_K]}
    """
    user_num = dataset.user_num
    item_num = dataset.item_num
    device   = config['device']

    model = model.to(device)
    recommendations = {}

    print(f"  Extracting top-{topk} recs for {user_num - 1} users...")

    with torch.no_grad():
        all_items = torch.arange(1, item_num).to(device)

        for user_id in range(1, user_num):
            user_tensor = torch.LongTensor([user_id]).to(device)

            interaction = {
                'user_id': user_tensor.repeat(item_num - 1),
                'item_id': all_items
            }

            scores = model.predict(interaction)
            _, topk_indices = torch.topk(scores, topk)
            topk_items = all_items[topk_indices].cpu().tolist()
            recommendations[user_id] = topk_items

            if user_id % 1000 == 0:
                print(f"    {user_id}/{user_num - 1} users done")

    return recommendations


def save_recommendations(recommendations, protocol_name, model_name, topk=10):
    """Save recommendation lists to JSON."""
    os.makedirs('recommendations', exist_ok=True)
    output_path = f"recommendations/{protocol_name}_{model_name}_top{topk}.json"

    recs_serializable = {str(k): v for k, v in recommendations.items()}
    with open(output_path, 'w') as f:
        json.dump(recs_serializable, f)

    print(f"  Saved: {output_path}")
    return output_path


if __name__ == '__main__':
    topk = 10

    for protocol_name, experiments in EXPERIMENT_SETS.items():
        print(f"\n{'='*60}")
        print(f"Protocol: {protocol_name}")
        print(f"{'='*60}")

        for model_name, config_file in experiments:
            output_path = f"recommendations/{protocol_name}_{model_name}_top{topk}.json"

            # Skip if already extracted
            if os.path.exists(output_path):
                print(f"  Skipping {model_name} — already exists: {output_path}")
                continue

            print(f"\n  Model: {model_name}")

            try:
                model, dataset, config = load_model_from_checkpoint(
                    model_name, config_file, protocol_name
                )
                recommendations = extract_top_k_recommendations(
                    model, dataset, config, topk=topk
                )
                save_recommendations(recommendations, protocol_name, model_name, topk=topk)

            except FileNotFoundError as e:
                print(f"  WARNING: {e} — skipping")
                continue

    print(f"\n{'='*60}")
    print("Extraction complete. Files saved to recommendations/")
    print(f"{'='*60}")
    print("\nRecommendation files available:")
    for f in sorted(glob.glob("recommendations/*.json")):
        size_mb = os.path.getsize(f) / 1024 / 1024
        print(f"  {f}  ({size_mb:.1f} MB)")