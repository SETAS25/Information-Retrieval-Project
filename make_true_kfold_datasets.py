import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

INPUT_INTER = Path("dataset/ml-1m/ml-1m.inter")
OUTPUT_ROOT = Path("dataset")
N_SPLITS = 5
SEED = 42

USER_COL = "user_id:token"
ITEM_COL = "item_id:token"
RATING_COL = "rating:float"
TIME_COL = "timestamp:float"


def main():
    if not INPUT_INTER.exists():
        raise FileNotFoundError(f"Could not find {INPUT_INTER}")

    df = pd.read_csv(INPUT_INTER, sep="\t")

    expected_cols = [USER_COL, ITEM_COL, RATING_COL, TIME_COL]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    # Keep only the columns your project uses
    df = df[expected_cols].copy()

    groups = df[USER_COL].values
    gkf = GroupKFold(n_splits=N_SPLITS)

    print(f"Loaded {len(df):,} interactions from {INPUT_INTER}")
    print(f"Unique users: {df[USER_COL].nunique():,}")
    print(f"Unique items: {df[ITEM_COL].nunique():,}")

    for fold_idx, (train_valid_idx, test_idx) in enumerate(gkf.split(df, groups=groups), start=1):
        fold_name = f"ml-1m_fold{fold_idx}"
        fold_dir = OUTPUT_ROOT / fold_name
        fold_dir.mkdir(parents=True, exist_ok=True)

        train_valid_df = df.iloc[train_valid_idx].copy()
        test_df = df.iloc[test_idx].copy()

        # Split train_valid users into train and valid users
        train_valid_users = train_valid_df[USER_COL].unique()

        gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED + fold_idx)
        user_df = pd.DataFrame({USER_COL: train_valid_users})

        train_user_idx, valid_user_idx = next(
            gss.split(user_df, groups=user_df[USER_COL].values)
        )

        train_users = set(user_df.iloc[train_user_idx][USER_COL].tolist())
        valid_users = set(user_df.iloc[valid_user_idx][USER_COL].tolist())

        train_df = train_valid_df[train_valid_df[USER_COL].isin(train_users)].copy()
        valid_df = train_valid_df[train_valid_df[USER_COL].isin(valid_users)].copy()

        dataset_name = fold_name
        train_path = fold_dir / f"{dataset_name}.train.inter"
        valid_path = fold_dir / f"{dataset_name}.valid.inter"
        test_path = fold_dir / f"{dataset_name}.test.inter"

        train_df.to_csv(train_path, sep="\t", index=False)
        valid_df.to_csv(valid_path, sep="\t", index=False)
        test_df.to_csv(test_path, sep="\t", index=False)

        print(f"\n{fold_name}")
        print(f"  train users: {train_df[USER_COL].nunique():,}, interactions: {len(train_df):,}")
        print(f"  valid users: {valid_df[USER_COL].nunique():,}, interactions: {len(valid_df):,}")
        print(f"  test users : {test_df[USER_COL].nunique():,}, interactions: {len(test_df):,}")
        print(f"  wrote: {train_path}")
        print(f"         {valid_path}")
        print(f"         {test_path}")


if __name__ == "__main__":
    main()