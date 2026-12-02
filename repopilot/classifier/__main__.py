"""Command line: python -m repopilot.classifier {collect,baseline,lora} --help"""

import argparse
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from repopilot.classifier.data import (
    REPO_LABELS,
    collect_issues,
    load_jsonl,
    save_jsonl,
    split_dataset,
)
from repopilot.classifier.tracking import dir_size_mb, evaluate_splits, log_run, p50_latency_ms
from repopilot.config import Settings

DATA_DIR = Path("data")
MODEL_DIR = Path("models")
SPLITS = ("train", "val", "test", "heldout")
EVAL_SPLITS = ("test", "heldout")


def _github_get_json(token: str) -> Any:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "RepoPilot"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    client = httpx.Client(
        base_url="https://api.github.com", headers=headers, timeout=30, follow_redirects=True
    )

    def get_json(path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        response = client.get(path, params=params)
        response.raise_for_status()  # fail loudly: a partial dataset would skew every result
        return response.json()

    return get_json


def collect(args: argparse.Namespace) -> int:
    token = Settings().github_token
    if not token:
        print("warning: no GITHUB_TOKEN, limited to 60 GitHub requests per hour", file=sys.stderr)
    rows = collect_issues(_github_get_json(token), REPO_LABELS, args.per_class)
    splits = split_dataset(rows)
    for name in SPLITS:
        save_jsonl(splits[name], args.data_dir / f"{name}.jsonl")
        counts = Counter(r["label"] for r in splits[name])
        print(f"{name:8} {len(splits[name]):5} {dict(sorted(counts.items()))}")
    return 0


def _load_splits(data_dir: Path) -> dict[str, list[dict[str, Any]]]:
    return {name: load_jsonl(data_dir / f"{name}.jsonl") for name in SPLITS}


def _report(
    name: str,
    splits: dict,
    predict: Any,
    model_path: Path,
    params: dict,
    seconds: float,
    extra: dict[str, float] | None = None,
) -> None:
    """Score on test + held-out repo, time single predictions, log everything to MLflow."""
    results = evaluate_splits(predict, splits, EVAL_SPLITS)
    extra = {
        "latency_p50_ms": p50_latency_ms(predict, [r["text"] for r in splits["test"]]),
        "model_size_mb": dir_size_mb(model_path),
        "train_seconds": seconds,
        **(extra or {}),
    }
    run_id = log_run(name, params, results, extra, model_path)
    print(
        f"| {name} | "
        + " | ".join(f"{results[s]['macro_f1']:.3f}" for s in EVAL_SPLITS)
        + f" | {extra['latency_p50_ms']:.1f} ms | {extra['model_size_mb']:.1f} MB "
        + f"| {seconds:.0f} s | {run_id[:8]} |"
    )


def baseline(args: argparse.Namespace) -> int:
    import joblib

    from repopilot.classifier.baseline import train_baseline

    splits = _load_splits(args.data_dir)
    started = time.perf_counter()
    model, info = train_baseline(splits["train"], splits["val"])
    seconds = time.perf_counter() - started
    path = args.model_dir / "baseline.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    params = {"model": "tfidf-ngram12 + logreg", **info}
    _report("tfidf-logreg", splits, lambda texts: list(model.predict(texts)), path, params, seconds)
    return 0


def lora(args: argparse.Namespace) -> int:
    from repopilot.classifier.lora import LoraClassifier, LoraConfig, train_lora

    splits = _load_splits(args.data_dir)
    config = LoraConfig(epochs=args.epochs)
    out_dir = args.model_dir / "lora"
    started = time.perf_counter()
    classifier, info = train_lora(splits["train"], splits["val"], out_dir, config)
    seconds = time.perf_counter() - started
    # Serving would run on CPU containers, so measure CPU latency too.
    on_cpu = LoraClassifier(classifier.model.to("cpu"), classifier.tokenizer, config, "cpu")
    test_texts = [r["text"] for r in splits["test"]]
    extra = {
        "latency_p50_ms_cpu": p50_latency_ms(on_cpu.predict, test_texts),
        "serving_size_mb": info["total_params"] * 4 / 1_000_000,  # fp32 base + adapter
    }
    print(
        f"CPU p50 latency {extra['latency_p50_ms_cpu']:.1f} ms, "
        f"serving size {extra['serving_size_mb']:.0f} MB"
    )
    _report("distilroberta-lora", splits, on_cpu.predict, out_dir, info, seconds, extra)
    return 0


PARITY_SAMPLE = 64
PARITY_MAX_DIFF = 1e-3  # fp32 export should match PyTorch to rounding error


def export(args: argparse.Namespace) -> int:
    """Export the LoRA model to ONNX for the API, gated on matching the PyTorch model.

    Accuracy is inherited from the trained model only if the outputs match, so this checks
    parity on real test issues instead of re-running the slow full evaluation.
    """
    import numpy as np
    import torch

    from repopilot.classifier.lora import LoraConfig, export_onnx, load_lora
    from repopilot.classifier.serve import OnnxIssueClassifier

    texts = [r["text"] for r in _load_splits(args.data_dir)["test"][:PARITY_SAMPLE]]
    started = time.perf_counter()
    out_dir = export_onnx(args.model_dir / "lora", args.model_dir / "issue-classifier", args.int8)
    seconds = time.perf_counter() - started
    reference = load_lora(args.model_dir / "lora", LoraConfig(), "cpu")
    with torch.no_grad():
        expected = torch.softmax(reference.model(**reference._encode(texts)).logits, -1).numpy()
    served = OnnxIssueClassifier(out_dir)
    actual = served.predict_proba(texts)
    max_diff = float(np.abs(actual - expected).max())
    agreement = float((actual.argmax(1) == expected.argmax(1)).mean())
    metrics = {
        "parity_max_prob_diff": max_diff,
        "parity_label_agreement": agreement,
        "latency_p50_ms": p50_latency_ms(served.predict, texts),
        "model_size_mb": dir_size_mb(out_dir / "model.onnx"),
        "export_seconds": seconds,
    }
    name = "distilroberta-lora-onnx" + ("-int8" if args.int8 else "")
    run_id = log_run(name, {"int8": args.int8, "parity_sample": len(texts)}, {}, metrics, out_dir)
    print(
        f"{name}: parity max prob diff {max_diff:.5f}, same label {agreement:.0%}, "
        f"{metrics['latency_p50_ms']:.0f} ms/issue, {metrics['model_size_mb']:.0f} MB, "
        f"MLflow run {run_id[:8]}"
    )
    if max_diff > PARITY_MAX_DIFF:
        print(f"PARITY FAILED: max prob diff {max_diff:.5f} > {PARITY_MAX_DIFF}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m repopilot.classifier")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    sub = parser.add_subparsers(dest="command", required=True)
    collect_cmd = sub.add_parser("collect", help="download labelled issues from GitHub")
    collect_cmd.add_argument("--per-class", type=int, default=400, help="per repo and class")
    sub.add_parser("baseline", help="train TF-IDF + logistic regression, log to MLflow")
    lora_cmd = sub.add_parser("lora", help="LoRA fine-tune DistilRoBERTa, log to MLflow")
    lora_cmd.add_argument("--epochs", type=int, default=3)
    export_cmd = sub.add_parser("export", help="LoRA -> ONNX for the API, parity-checked")
    export_cmd.add_argument("--int8", action="store_true", help="quantise (smaller, less exact)")
    args = parser.parse_args(argv)
    commands = {"collect": collect, "baseline": baseline, "lora": lora, "export": export}
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
