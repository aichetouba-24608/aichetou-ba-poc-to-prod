"""Model registry: keeps track of every trained model version in models/registry.json.

Each entry looks like:
    {"id": "ml-v2", "type": "ml", "version": 2, "file": "aichetou_ba_ml_v2.joblib",
     "created_at": "2026-12-14T09:30:00", "metrics": {...}, "n_train": 2945, "data": "..."}

Users can ask for a precise version ("ml-v1") or just a type ("ml" = latest ml version).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from src import config

REGISTRY_PATH = config.MODELS_DIR / "registry.json"
EXTENSIONS = {"ml": ".joblib", "dl": ".pt", "bert": ""}  # bert is saved as a folder


def _read(path: Path = REGISTRY_PATH) -> list:
    if not path.exists():
        return []
    return json.loads(path.read_text())


def _write(entries: list, path: Path = REGISTRY_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2))


def list_models(path: Path = REGISTRY_PATH) -> list:
    """All versions, newest first, with a flag on the latest version of each type."""
    entries = sorted(_read(path), key=lambda e: (e["type"], -e["version"]))
    latest = {}
    for e in entries:
        latest.setdefault(e["type"], e["id"])
    return [dict(e, latest=(latest[e["type"]] == e["id"])) for e in entries]


def next_version(model_type: str, path: Path = REGISTRY_PATH) -> int:
    versions = [e["version"] for e in _read(path) if e["type"] == model_type]
    return max(versions, default=0) + 1


def model_file(model_type: str, version: int) -> str:
    return f"{config.AUTHOR}_{model_type}_v{version}{EXTENSIONS[model_type]}"


def register(model_type: str, version: int, metrics: dict, n_train: int, data: str,
             path: Path = REGISTRY_PATH, extra: dict | None = None) -> dict:
    entry = {
        "id": f"{model_type}-v{version}",
        "type": model_type,
        "version": version,
        "file": model_file(model_type, version),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": metrics,
        "n_train": n_train,
        "data": data,
        **(extra or {}),
    }
    entries = [e for e in _read(path) if e["id"] != entry["id"]]
    _write(entries + [entry], path)
    return entry


def resolve(model_id: str, path: Path = REGISTRY_PATH) -> dict:
    """'ml' -> latest ml version ; 'ml-v1' -> that exact version."""
    entries = list_models(path)
    for e in entries:
        if e["id"] == model_id or (e["type"] == model_id and e["latest"]):
            return e
    raise KeyError(model_id)
