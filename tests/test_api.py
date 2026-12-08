import pytest
from fastapi.testclient import TestClient

from src import config
from src.api.app import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_rejects_empty_title():
    assert client.post("/predict", json={"titles": ["  "]}).status_code == 422


@pytest.mark.skipif(not config.ML_MODEL_PATH.exists(), reason="ML model not trained")
def test_predict_ml():
    r = client.post("/predict", json={"titles": ["How to parse JSON in python"], "model": "ml", "k": 3})
    assert r.status_code == 200
    preds = r.json()["results"][0]["predictions"]
    assert len(preds) == 3 and preds[0]["tag"] == "python"


@pytest.mark.skipif(not config.DL_MODEL_PATH.exists(), reason="DL model not trained")
def test_predict_dl():
    r = client.post("/predict", json={"titles": ["jquery click event not firing"], "model": "dl"})
    assert r.status_code == 200
    assert r.json()["results"][0]["predictions"][0]["tag"] == "jquery"
