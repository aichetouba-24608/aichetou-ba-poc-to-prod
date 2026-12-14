"""Load a registered model and predict tags for new titles.

Usage:
    python -m src.predict --model ml "How do I sort a list of dicts by value?"
    python -m src.predict --model ml-v1 "How do I sort a list of dicts by value?"
"""
import argparse
from functools import lru_cache

from src import config, registry
from src.preprocessing.data import clean_text


@lru_cache(maxsize=4)
def _load(model_type: str, file: str):
    path = config.MODELS_DIR / file
    if not path.exists():
        raise FileNotFoundError(path)
    if model_type == "ml":
        from src.models.ml_model import MLTagClassifier
        return MLTagClassifier.load(path)
    if model_type == "dl":
        # production: ONNX Runtime (light). PyTorch checkpoint only as a fallback.
        if path.with_suffix(".onnx").exists():
            from src.models.dl_onnx import DLOnnxPredictor
            return DLOnnxPredictor.load(path)
        from src.models.dl_model import DLTagClassifier
        return DLTagClassifier.load(path)
    if model_type == "bert":
        from src.models.bert_model import BertTagClassifier
        return BertTagClassifier.load(path)
    raise ValueError(model_type)


def predict_tags(titles, model_id="ml", k=3, threshold=config.CONFIDENCE_THRESHOLD):
    """model_id: a type ('ml' = latest version) or a precise version ('ml-v1').

    If the best probability is below `threshold`, the model is not sure enough:
    predicted_tag is None and confident is False (the suggestions are still returned).
    """
    entry = registry.resolve(model_id)
    model = _load(entry["type"], entry["file"])
    inputs = list(titles) if entry["type"] == "bert" else [clean_text(t) for t in titles]
    results = []
    for t, preds in zip(titles, model.predict_top_k(inputs, k)):
        best_tag, best_p = preds[0]
        confident = best_p >= threshold
        results.append({
            "title": t,
            "predicted_tag": best_tag if confident else None,
            "confident": confident,
            "predictions": [{"tag": tag, "probability": round(p, 4)} for tag, p in preds],
        })
    return entry["id"], results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ml", help="ml, dl, or a version such as ml-v1")
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=config.CONFIDENCE_THRESHOLD)
    parser.add_argument("titles", nargs="+")
    args = parser.parse_args()
    used, results = predict_tags(args.titles, args.model, args.k, args.threshold)
    print(f"model: {used} | threshold: {args.threshold}")
    for r in results:
        print(r["title"], "->", r["predicted_tag"] or "UNCERTAIN")
        for p in r["predictions"]:
            print(f"   {p['tag']:<15} {p['probability']:.3f}")
