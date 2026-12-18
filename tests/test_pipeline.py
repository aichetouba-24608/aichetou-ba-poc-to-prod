"""Tests of the two gates of the retraining workflow."""
import pandas as pd

from src.data_quality import check_file
from src.pipeline import quality_gate


def _csv(tmp_path, df, name="batch.csv"):
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


def _good_df(n=200):
    return pd.DataFrame({"post_id": range(n), "tag_name": "python", "tag_id": 1,
                         "tag_position": 0, "title": [f"question {i}" for i in range(n)]})


def test_good_file_passes(tmp_path):
    assert check_file(_csv(tmp_path, _good_df()))["passed"]


def test_missing_column_is_rejected(tmp_path):
    result = check_file(_csv(tmp_path, _good_df().drop(columns="title")))
    assert not result["passed"] and "missing columns" in result["problems"][0]


def test_too_small_or_empty_titles_are_rejected(tmp_path):
    assert not check_file(_csv(tmp_path, _good_df(10)))["passed"]
    df = _good_df()
    df.loc[:50, "title"] = ""
    assert not check_file(_csv(tmp_path, df))["passed"]


GATE = {"min_metrics": {"ml": {"accuracy": 0.5, "top3_accuracy": 0.7}}, "max_drop": 0.02}


def test_gate_accepts_a_good_model():
    ok, reasons = quality_gate("ml", {"accuracy": 0.58, "top3_accuracy": 0.77},
                               {"accuracy": 0.57, "top3_accuracy": 0.76}, GATE)
    assert ok and reasons == []


def test_gate_rejects_below_minimum():
    ok, reasons = quality_gate("ml", {"accuracy": 0.45, "top3_accuracy": 0.77}, None, GATE)
    assert not ok and "minimum" in reasons[0]


def test_gate_rejects_regression_against_production():
    ok, reasons = quality_gate("ml", {"accuracy": 0.53, "top3_accuracy": 0.76},
                               {"accuracy": 0.57, "top3_accuracy": 0.76}, GATE)
    assert not ok and "worse than production" in reasons[0]


def test_gate_tolerates_small_noise():
    ok, _ = quality_gate("ml", {"accuracy": 0.555, "top3_accuracy": 0.75},
                         {"accuracy": 0.57, "top3_accuracy": 0.76}, GATE)
    assert ok
