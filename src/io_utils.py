"""Small helpers for reading and writing tables."""

import pandas as pd


def save_table(df: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def load_table(path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run the earlier step that creates it first."
        )
    return pd.read_parquet(path)
