import pytest

from repopilot.classifier.baseline import train_baseline
from repopilot.classifier.metrics import score

TEMPLATES = {
    "bug": "crash error exception traceback when calling {w}",
    "feature": "please add support for {w} it would be nice to have",
    "question": "how do I use {w} is there a way to",
}
WORDS = ["parser", "config", "server", "cache", "router", "client", "schema", "plugin"]


def _rows(n_per_class: int, offset: int = 0) -> list[dict]:
    return [
        {"text": tpl.format(w=WORDS[(i + offset) % len(WORDS)]) + f" item{i}", "label": cls}
        for cls, tpl in TEMPLATES.items()
        for i in range(n_per_class)
    ]


def test_score_reports_macro_f1_per_class_f1_and_confusion() -> None:
    result = score(["bug", "bug", "feature", "question"], ["bug", "feature", "feature", "question"])

    assert result["accuracy"] == 0.75
    assert result["f1_question"] == 1.0
    assert result["f1_bug"] == pytest.approx(2 / 3)
    assert result["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)
    assert result["confusion"] == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_train_baseline_picks_c_on_val_and_learns_the_classes() -> None:
    model, info = train_baseline(_rows(20), _rows(5, offset=3), grid=(0.1, 10.0))

    predictions = model.predict(["exception traceback in the router", "how do I use the cache"])

    assert info["C"] in (0.1, 10.0)
    assert set(info["val_macro_f1_by_C"]) == {0.1, 10.0}
    assert list(predictions) == ["bug", "question"]


def test_paired_bootstrap_detects_a_clearly_better_model() -> None:
    from repopilot.classifier.metrics import paired_bootstrap_f1_diff

    y = ["bug", "feature", "question"] * 40
    worse = ["bug"] * len(y)
    better = list(y)

    result = paired_bootstrap_f1_diff(y, worse, better, rounds=200)
    same = paired_bootstrap_f1_diff(y, better, better, rounds=50)

    assert result["ci_low"] > 0
    assert same == {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
