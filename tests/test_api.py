"""API tests on the models that are really deployed (models/registry.json).

These tests are the safety net of the workflow: after a retraining, if they fail,
the new version must not be deployed.
"""
from fastapi.testclient import TestClient

from src.api.app import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_models_lists_versions_with_metrics():
    models = client.get("/models").json()
    assert len(models) >= 2
    types = {m["type"] for m in models}
    assert {"ml", "dl"} <= types
    for m in models:
        assert {"id", "version", "created_at", "metrics", "latest"} <= set(m)
        assert 0 <= m["metrics"]["accuracy"] <= 1


def test_every_listed_model_answers():
    for m in client.get("/models").json():
        if m["type"] == "bert":
            continue
        r = client.post("/predict", json={"titles": ["How to parse JSON in python"], "model": m["id"]})
        assert r.status_code == 200, m["id"]
        assert r.json()["model"] == m["id"]
        assert len(r.json()["results"][0]["predictions"]) == 3


def test_type_gives_latest_version():
    latest = {m["type"]: m["id"] for m in client.get("/models").json() if m["latest"]}
    r = client.post("/predict", json={"titles": ["jquery click event not firing"], "model": "ml"})
    assert r.json()["model"] == latest["ml"]


def test_predictions_are_sensible():
    r = client.post("/predict", json={"titles": ["How to parse JSON in python"], "model": "ml"})
    assert r.json()["results"][0]["predictions"][0]["tag"] == "python"


def test_unknown_model_is_404():
    assert client.post("/predict", json={"titles": ["x"], "model": "ml-v999"}).status_code == 404


def test_rejects_empty_title():
    assert client.post("/predict", json={"titles": ["  "]}).status_code == 422


def test_predict_file_returns_csv():
    csv = "title\nHow to parse JSON in python\njquery click event not firing\n"
    r = client.post("/predict/file", files={"file": ("q.csv", csv, "text/csv")}, data={"model": "ml"})
    assert r.status_code == 200
    lines = r.text.strip().splitlines()
    assert lines[0].startswith("title,predicted_tag,probability")
    assert len(lines) == 3 and ",python," in lines[1]


def test_predict_file_needs_title_column():
    r = client.post("/predict/file", files={"file": ("q.csv", "text\nhello\n", "text/csv")})
    assert r.status_code == 400


def test_threshold_flags_uncertain_predictions():
    title = ["How to parse JSON in python"]
    sure = client.post("/predict", json={"titles": title, "model": "ml", "threshold": 0.5}).json()["results"][0]
    assert sure["confident"] and sure["predicted_tag"] == "python"
    # with an impossible threshold, nothing is confident: no tag is imposed, suggestions are kept
    unsure = client.post("/predict", json={"titles": title, "model": "ml", "threshold": 1.0}).json()["results"][0]
    assert not unsure["confident"] and unsure["predicted_tag"] is None
    assert len(unsure["predictions"]) == 3


def test_threshold_in_batch_file():
    csv = "title\nHow to parse JSON in python\n"
    r = client.post("/predict/file", files={"file": ("q.csv", csv, "text/csv")}, data={"threshold": "1.0"})
    assert "uncertain" in r.text and "confident" in r.text.splitlines()[0]
