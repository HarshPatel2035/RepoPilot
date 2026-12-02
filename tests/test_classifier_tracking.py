from pathlib import Path

import pytest

from repopilot.classifier.tracking import evaluate_splits, log_run, p50_latency_ms

SPLITS = {
    "test": [{"text": "crash", "label": "bug"}, {"text": "how to", "label": "question"}],
    "heldout": [{"text": "add x", "label": "feature"}],
}


def always_bug(texts: list[str]) -> list[str]:
    return ["bug"] * len(texts)


def test_evaluate_splits_scores_each_named_split() -> None:
    results = evaluate_splits(always_bug, SPLITS, ("test", "heldout"))

    assert results["test"]["accuracy"] == 0.5
    assert results["heldout"]["accuracy"] == 0.0


def test_p50_latency_is_positive_and_classifies_one_text_at_a_time() -> None:
    batch_sizes: list[int] = []

    def predict(texts: list[str]) -> list[str]:
        batch_sizes.append(len(texts))
        return always_bug(texts)

    assert p50_latency_ms(predict, ["a", "b", "c"]) >= 0
    assert set(batch_sizes) == {1}


def test_log_run_records_params_metrics_and_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)  # keep the test's mlflow.db and artifacts out of the repo
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    model = tmp_path / "model.bin"
    model.write_bytes(b"weights")
    results = evaluate_splits(always_bug, SPLITS, ("test",))

    run_id = log_run("unit", {"C": 1.0}, results, {"latency_p50_ms": 1.5}, model)

    run = mlflow.get_run(run_id)
    assert run.data.params == {"C": "1.0"}
    assert run.data.metrics["test_accuracy"] == 0.5
    assert run.data.metrics["latency_p50_ms"] == 1.5
    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(run_id, "model")}
    assert artifacts == {"model/model.bin"}
