import pandas as pd
import pytest

from src.preprocessing.data import clean_text, load_main_tag_dataset, make_splits


def test_clean_text_keeps_tag_symbols():
    assert clean_text("  How to use C# and C++ in .NET?! ") == "how to use c# and c++ in .net"


@pytest.fixture
def tiny_csv(tmp_path):
    rows = []
    for i in range(40):
        rows.append({"post_id": i, "tag_name": "python", "tag_id": 1, "tag_position": 0, "title": f"python q {i}"})
        rows.append({"post_id": 100 + i, "tag_name": "java", "tag_id": 2, "tag_position": 0, "title": f"java q {i}"})
        rows.append({"post_id": i, "tag_name": "list", "tag_id": 3, "tag_position": 1, "title": f"python q {i}"})
    rows.append({"post_id": 999, "tag_name": "rare", "tag_id": 4, "tag_position": 0, "title": "rare tag"})
    path = tmp_path / "posts.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_keeps_main_tag_and_drops_rare(tiny_csv):
    df = load_main_tag_dataset(tiny_csv, min_samples=30)
    assert set(df.tag_name) == {"python", "java"}
    assert df.post_id.is_unique
    assert len(df) == 80


def test_splits_are_disjoint_and_complete(tiny_csv):
    df = load_main_tag_dataset(tiny_csv, min_samples=30)
    s = make_splits(df)
    ids = [set(x.post_id) for x in (s.train, s.val, s.test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert sum(len(x) for x in ids) == len(df)
