from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from repopilot.classifier.data import CLASSES


def score(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    """Macro-F1 is the headline: it weights the rarer 'question' class as much as 'bug'."""
    per_class = f1_score(y_true, y_pred, labels=list(CLASSES), average=None, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(CLASSES), average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        **{f"f1_{cls}": float(f) for cls, f in zip(CLASSES, per_class, strict=True)},
        # rows = true class, columns = predicted class, both in CLASSES order
        "confusion": confusion_matrix(y_true, y_pred, labels=list(CLASSES)).tolist(),
    }


def paired_bootstrap_f1_diff(
    y_true: list[str], pred_a: list[str], pred_b: list[str], rounds: int = 2_000, seed: int = 13
) -> dict[str, float]:
    """95% interval for macro-F1(b) - macro-F1(a), resampling the same issues for both models.

    If the interval excludes 0, the difference is unlikely to be luck of the test sample.
    """
    rng = np.random.default_rng(seed)
    y, a, b = np.array(y_true), np.array(pred_a), np.array(pred_b)
    labels = list(CLASSES)
    diffs = []
    for _ in range(rounds):
        idx = rng.integers(0, len(y), len(y))
        f1_a = f1_score(y[idx], a[idx], labels=labels, average="macro", zero_division=0)
        f1_b = f1_score(y[idx], b[idx], labels=labels, average="macro", zero_division=0)
        diffs.append(f1_b - f1_a)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(np.mean(diffs)), "ci_low": float(low), "ci_high": float(high)}
