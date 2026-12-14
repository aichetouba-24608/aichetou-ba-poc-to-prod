import pytest

from src import registry


def test_versions_increase_and_latest_is_flagged(tmp_path):
    reg = tmp_path / "registry.json"
    assert registry.next_version("ml", reg) == 1
    registry.register("ml", 1, {"accuracy": 0.5}, 100, "a.csv", reg)
    assert registry.next_version("ml", reg) == 2
    registry.register("ml", 2, {"accuracy": 0.6}, 200, "a.csv, b.csv", reg)
    registry.register("dl", 1, {"accuracy": 0.4}, 100, "a.csv", reg)

    models = registry.list_models(reg)
    assert [m["id"] for m in models] == ["dl-v1", "ml-v2", "ml-v1"]
    assert {m["id"] for m in models if m["latest"]} == {"dl-v1", "ml-v2"}


def test_resolve_type_or_exact_version(tmp_path):
    reg = tmp_path / "registry.json"
    registry.register("ml", 1, {}, 1, "a.csv", reg)
    registry.register("ml", 2, {}, 1, "a.csv", reg)
    assert registry.resolve("ml", reg)["id"] == "ml-v2"      # type -> latest
    assert registry.resolve("ml-v1", reg)["id"] == "ml-v1"   # exact version
    with pytest.raises(KeyError):
        registry.resolve("ml-v9", reg)


def test_file_name_contains_author_and_version():
    assert registry.model_file("ml", 3) == "aichetou_ba_ml_v3.joblib"
    assert registry.model_file("dl", 1) == "aichetou_ba_dl_v1.pt"
