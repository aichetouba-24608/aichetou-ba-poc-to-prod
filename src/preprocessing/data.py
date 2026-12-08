"""Load the Stack Overflow dataset and build train/val/test splits.

Task: predict the main tag of a post (tag_position == 0) from its title.
"""
import re
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def clean_text(text: str) -> str:
    """Lowercase and normalise whitespace, keeping symbols meaningful in tags (c#, c++, .net)."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9#+.\-_ ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_main_tag_dataset(path=config.DATA_PATH, min_samples=config.MIN_SAMPLES_PER_TAG) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"post_id", "tag_name", "tag_position", "title"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    main = (
        df[df["tag_position"] == 0]
        .dropna(subset=["title", "tag_name"])
        .drop_duplicates("post_id")[["post_id", "title", "tag_name"]]
    )
    counts = main["tag_name"].value_counts()
    kept = counts[counts >= min_samples].index
    main = main[main["tag_name"].isin(kept)].reset_index(drop=True)
    main["text"] = main["title"].map(clean_text)
    return main


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    labels: list


def make_splits(df: pd.DataFrame, seed: int = config.SEED) -> Splits:
    train_val, test = train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df["tag_name"], random_state=seed
    )
    val_ratio = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_ratio, stratify=train_val["tag_name"], random_state=seed
    )
    labels = sorted(df["tag_name"].unique())
    return Splits(train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), labels)
