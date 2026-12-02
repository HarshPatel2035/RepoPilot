"""Evaluate a trained classifier the same way for every model, and record it in MLflow."""

import os
import time
from collections.abc import Callable
from pathlib import Path
from statistics import median
from typing import Any

from repopilot.classifier.metrics import score

Predict = Callable[[list[str]], list[str]]
LATENCY_SAMPLES = 100


def evaluate_splits(
    predict: Predict, splits: dict[str, list[dict[str, Any]]], names: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    return {
        name: score([r["label"] for r in splits[name]], predict([r["text"] for r in splits[name]]))
        for name in names
    }


def p50_latency_ms(predict: Predict, texts: list[str]) -> float:
    """Median time to classify ONE issue, the way the API would call it."""
    predict(texts[:1])  # warm-up (lazy init, GPU kernels)
    timings = []
    for text in texts[:LATENCY_SAMPLES]:
        started = time.perf_counter()
        predict([text])
        timings.append((time.perf_counter() - started) * 1000)
    return median(timings)


def dir_size_mb(path: Path) -> float:
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return sum(f.stat().st_size for f in files) / 1_000_000


def log_run(
    run_name: str,
    params: dict[str, Any],
    results: dict[str, dict[str, Any]],
    extra_metrics: dict[str, float],
    model_path: Path,
    experiment: str = "issue-classifier",
) -> str:
    """One MLflow run: params, flattened metrics, confusion matrices and the model files."""
    import mlflow  # heavy import, training-only dependency

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        metrics = {
            f"{split}_{name}": value
            for split, scores in results.items()
            for name, value in scores.items()
            if isinstance(value, float)
        }
        mlflow.log_metrics({**metrics, **extra_metrics})
        mlflow.log_dict(results, "results.json")  # includes confusion matrices
        if model_path.is_dir():
            mlflow.log_artifacts(str(model_path), artifact_path="model")
        else:
            mlflow.log_artifact(str(model_path), artifact_path="model")
        return run.info.run_id
