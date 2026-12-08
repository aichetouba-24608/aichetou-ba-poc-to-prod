"""Load a trained model and predict tags for new titles.

Usage:
    python -m src.predict --model ml "How do I sort a list of dicts by value?"
"""
import argparse
from functools import lru_cache

from src import config
from src.preprocessing.data import clean_text


@lru_cache(maxsize=3)
def load_model(model_name: str):
    if model_name == "ml":
        from src.models.ml_model import MLTagClassifier
        return MLTagClassifier.load(config.ML_MODEL_PATH)
    if model_name == "dl":
        from src.models.dl_model import DLTagClassifier
        return DLTagClassifier.load(config.DL_MODEL_PATH)
    if model_name == "bert":
        from src.models.bert_model import BertTagClassifier
        return BertTagClassifier.load(config.BERT_MODEL_DIR)
    raise ValueError(f"Unknown model: {model_name}")


def predict_tags(titles, model_name="ml", k=3):
    model = load_model(model_name)
    inputs = list(titles) if model_name == "bert" else [clean_text(t) for t in titles]
    return [
        {"title": t, "predictions": [{"tag": tag, "probability": round(p, 4)} for tag, p in preds]}
        for t, preds in zip(titles, model.predict_top_k(inputs, k))
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ml", "dl", "bert"], default="ml")
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("titles", nargs="+")
    args = parser.parse_args()
    for r in predict_tags(args.titles, args.model, args.k):
        print(r["title"])
        for p in r["predictions"]:
            print(f"   {p['tag']:<15} {p['probability']:.3f}")
