from pathlib import Path
import torch.distributed as dist

from recbole.config import Config
from recbole.data import create_dataset

# Create base dataset directory if it does not exist
Path("./dataset").mkdir(parents=True, exist_ok=True)

# Optional safety patch:
# Some older RecBole code may call torch.distributed.barrier()
# even when you're not in a distributed setup.
if hasattr(dist, "barrier"):
    dist.barrier = lambda *args, **kwargs: None

config_dict = {
    "data_path": "./dataset",
    "load_col": {
        "inter": ["user_id", "item_id", "rating", "timestamp"]
    },
}

config = Config(
    model="BPR",
    dataset="ml-1m",
    config_dict=config_dict
)

dataset = create_dataset(config)
print(dataset)