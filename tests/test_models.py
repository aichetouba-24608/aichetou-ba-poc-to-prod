"""Fast tests on a toy dataset: models must learn, predict and survive a save/load round trip."""
from src.models.dl_model import DLTagClassifier
from src.models.ml_model import MLTagClassifier

TEXTS = ["python list comprehension", "python dict sort", "python pandas dataframe",
         "java arraylist", "java spring bean", "java jvm memory"] * 5
LABELS = (["python"] * 3 + ["java"] * 3) * 5


def test_ml_model_fit_predict_save_load(tmp_path):
    model = MLTagClassifier().fit(TEXTS, LABELS)
    assert model.predict(["python dict"]) == ["python"]
    top = model.predict_top_k(["java spring"], k=2)[0]
    assert top[0][0] == "java" and len(top) == 2
    path = tmp_path / "ml.joblib"
    model.save(path)
    assert MLTagClassifier.load(path).predict(["java jvm"]) == ["java"]


def test_dl_model_fit_predict_save_load(tmp_path):
    model = DLTagClassifier({"epochs": 15, "max_len": 8, "embed_dim": 16, "num_filters": 8,
                             "batch_size": 8, "patience": 15})
    model.fit(TEXTS, LABELS, TEXTS[:6], LABELS[:6], verbose=False)
    assert model.predict(["python pandas"]) == ["python"]
    probs = [p for _, p in model.predict_top_k(["java"], k=2)[0]]
    assert abs(sum(probs) - 1) < 1e-4
    path = tmp_path / "dl.pt"
    model.save(path)
    assert DLTagClassifier.load(path).predict(["java arraylist"]) == ["java"]
