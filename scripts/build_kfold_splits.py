import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build user-stratified k-fold benchmark .inter files for RecBole."
    )
    parser.add_argument(
        "--input",
        default="../dataset/ml-1m/ml-1m.inter",
        help="Path to the source .inter file.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of outer folds.",
    )
    parser.add_argument(
        "--valid-ratio",
        type=float,
        default=0.1,
        help="Validation ratio as a fraction of each user's total interactions.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for user-wise shuffling.",
    )
    return parser.parse_args()


def split_user_indices(indices, k):
    return [chunk.tolist() for chunk in np.array_split(indices, k)]


def build_fold_indices(user_indices, fold_id, valid_ratio):
    train_parts = []
    valid_parts = []
    test_parts = []

    for chunks in user_indices.values():
        test_idx = chunks[fold_id]
        remaining_idx = [
            idx
            for chunk_id, chunk in enumerate(chunks)
            if chunk_id != fold_id
            for idx in chunk
        ]
        total_user_inters = len(test_idx) + len(remaining_idx)
        valid_target = int(round(total_user_inters * valid_ratio))

        if remaining_idx:
            valid_target = max(1, valid_target)
            valid_target = min(valid_target, len(remaining_idx) - 1)
        else:
            valid_target = 0

        valid_idx = remaining_idx[:valid_target]
        train_idx = remaining_idx[valid_target:]

        train_parts.extend(train_idx)
        valid_parts.extend(valid_idx)
        test_parts.extend(test_idx)

    return (
        sorted(train_parts),
        sorted(valid_parts),
        sorted(test_parts),
    )


def write_fold(df, dataset_name, output_dir, fold_id, split_name, indices):
    output_path = output_dir / f"{dataset_name}.fold{fold_id}_{split_name}.inter"
    df.iloc[indices].to_csv(output_path, sep="\t", index=False)
    return output_path


def main():
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if args.k < 2:
        raise ValueError("--k must be at least 2.")
    if not (0 < args.valid_ratio < 1):
        raise ValueError("--valid-ratio must be between 0 and 1.")

    output_dir = input_path.parent
    dataset_name = input_path.stem
    df = pd.read_csv(input_path, sep="\t")
    user_col = next(col for col in df.columns if col.startswith("user_id"))

    rng = np.random.default_rng(args.seed)
    user_indices = {}

    for user_id, group in df.groupby(user_col, sort=False):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        user_indices[user_id] = split_user_indices(indices, args.k)

    manifest = []
    for fold_id in range(args.k):
        train_idx, valid_idx, test_idx = build_fold_indices(
            user_indices, fold_id, args.valid_ratio
        )
        train_path = write_fold(df, dataset_name, output_dir, fold_id, "train", train_idx)
        valid_path = write_fold(df, dataset_name, output_dir, fold_id, "valid", valid_idx)
        test_path = write_fold(df, dataset_name, output_dir, fold_id, "test", test_idx)
        manifest.append(
            {
                "fold": fold_id,
                "train_file": str(train_path),
                "valid_file": str(valid_path),
                "test_file": str(test_path),
                "train_interactions": len(train_idx),
                "valid_interactions": len(valid_idx),
                "test_interactions": len(test_idx),
            }
        )

    print("Built k-fold benchmark files:")
    for item in manifest:
        print(
            f"fold {item['fold']}: "
            f"train={item['train_interactions']}, "
            f"valid={item['valid_interactions']}, "
            f"test={item['test_interactions']}"
        )


if __name__ == "__main__":
    main()
