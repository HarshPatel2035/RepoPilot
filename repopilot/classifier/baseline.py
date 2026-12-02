"""Baseline: TF-IDF word n-grams + logistic regression. Fast, small and easy to explain."""

from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from repopilot.classifier.metrics import score

C_GRID = (0.3, 1.0, 3.0, 10.0)  # inverse regularisation strength, picked on the val split


def build_baseline(c: float, seed: int = 13) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True
                ),
            ),
            (
                "clf",
                LogisticRegression(C=c, max_iter=2_000, class_weight="balanced", random_state=seed),
            ),
        ]
    )


def train_baseline(
    train: list[dict[str, Any]], val: list[dict[str, Any]], grid: tuple[float, ...] = C_GRID
) -> tuple[Pipeline, dict[str, Any]]:
    """Fit one model per C, keep the best val macro-F1, refit on train + val."""
    x_train, y_train = [r["text"] for r in train], [r["label"] for r in train]
    x_val, y_val = [r["text"] for r in val], [r["label"] for r in val]
    val_f1 = {
        c: score(y_val, list(build_baseline(c).fit(x_train, y_train).predict(x_val)))["macro_f1"]
        for c in grid
    }
    best_c = max(grid, key=lambda c: val_f1[c])
    model = build_baseline(best_c).fit(x_train + x_val, y_train + y_val)
    return model, {"C": best_c, "val_macro_f1_by_C": val_f1}
