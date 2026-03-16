from recbole.config import Config
from recbole.data import create_dataset
from recbole.data.dataset.dataset import Dataset

# Tell RecBole not to attempt any download
Dataset._download = lambda self: None

config_dict = {
    'model': 'BPR',
    'dataset': 'ml-1m',
    'data_path': './dataset',
    'load_col': {'inter': ['user_id', 'item_id', 'rating', 'timestamp']},
}

config = Config(model='BPR', dataset='ml-1m', config_dict=config_dict)
dataset = create_dataset(config)
print(dataset)