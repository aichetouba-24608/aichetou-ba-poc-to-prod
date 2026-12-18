"""Gate 1 of the workflow: check every data file before any training.

A file that fails a check stops the pipeline: no training, no deployment.
"""
from pathlib import Path

import pandas as pd

from src import config
from src.preprocessing.data import REQUIRED_COLUMNS


def check_file(path: Path, rules: dict = config.DATA_CHECKS) -> dict:
    """Return {"file", "rows", "passed", "problems": [...]} for one CSV file."""
    path = Path(path)
    problems = []
    try:
        df = pd.read_csv(path)
    except Exception as e:  # unreadable file
        return {"file": path.name, "rows": 0, "passed": False, "problems": [f"cannot be read as CSV ({e})"]}

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        problems.append(f"missing columns: {sorted(missing)}")
        return {"file": path.name, "rows": len(df), "passed": False, "problems": problems}

    if len(df) < rules["min_rows"]:
        problems.append(f"only {len(df)} rows (minimum {rules['min_rows']})")

    empty = df["title"].isna() | (df["title"].astype(str).str.strip() == "")
    if empty.mean() > rules["max_empty_title_ratio"]:
        problems.append(f"{empty.mean():.0%} empty titles (maximum {rules['max_empty_title_ratio']:.0%})")

    dup = df.duplicated(["post_id", "tag_name"]).mean()
    if dup > rules["max_duplicate_row_ratio"]:
        problems.append(f"{dup:.0%} duplicated rows (maximum {rules['max_duplicate_row_ratio']:.0%})")

    if not pd.api.types.is_numeric_dtype(df["tag_position"]) or (df["tag_position"] < 0).any():
        problems.append("tag_position must be a number >= 0")
    elif not (df["tag_position"] == 0).any():
        problems.append("no main tag (tag_position == 0)")

    return {"file": path.name, "rows": len(df), "passed": not problems, "problems": problems}


def check_folder(folder: Path = config.DATA_DIR) -> list:
    return [check_file(p) for p in sorted(Path(folder).glob("*.csv"))]
