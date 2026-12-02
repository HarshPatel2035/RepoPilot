"""Tests the real ONNX serving path against a tiny hand-built model, so no download is needed.

The tiny model's logits are the sum of each (non-padding) token's row: "crash" votes bug,
"add" votes feature, "how" votes question.
"""

from pathlib import Path

import numpy as np
import pytest

from repopilot.classifier.data import CLASSES
from repopilot.classifier.serve import OnnxIssueClassifier

onnx = pytest.importorskip("onnx")

VOCAB = {"<pad>": 0, "<unk>": 1, "crash": 2, "add": 3, "how": 4}


def _write_tiny_model(model_dir: Path) -> Path:
    from onnx import TensorProto, helper, numpy_helper
    from tokenizers import Tokenizer, models, pre_tokenizers

    votes = np.zeros((len(VOCAB), len(CLASSES)), dtype=np.float32)
    votes[VOCAB["crash"], 0] = votes[VOCAB["add"], 1] = votes[VOCAB["how"], 2] = 5.0
    nodes = [
        helper.make_node("Gather", ["votes", "input_ids"], ["per_token"]),
        helper.make_node("Cast", ["attention_mask"], ["mask"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["mask", "axis2"], ["mask3"]),
        helper.make_node("Mul", ["per_token", "mask3"], ["masked"]),
        helper.make_node("ReduceSum", ["masked", "axis1"], ["logits"], keepdims=0),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny-issue-classifier",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "tokens"]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "tokens"]),
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", len(CLASSES)])],
        initializer=[
            numpy_helper.from_array(votes, "votes"),
            numpy_helper.from_array(np.array([2], dtype=np.int64), "axis2"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "axis1"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9  # readable by every recent onnxruntime
    model_dir.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(model_dir / "model.onnx"))

    tokenizer = Tokenizer(models.WordLevel(VOCAB, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(model_dir / "tokenizer.json"))
    return model_dir


@pytest.fixture
def classifier(tmp_path: Path) -> OnnxIssueClassifier:
    return OnnxIssueClassifier(_write_tiny_model(tmp_path / "model"))


def test_predict_handles_a_padded_batch_of_different_lengths(
    classifier: OnnxIssueClassifier,
) -> None:
    texts = ["crash", "please add this new thing", "how do I"]

    assert classifier.predict(texts) == ["bug", "feature", "question"]


def test_predict_proba_rows_are_probabilities(classifier: OnnxIssueClassifier) -> None:
    probs = classifier.predict_proba(["crash", "add how how"])

    assert probs.shape == (2, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs[1].argmax() == CLASSES.index("question")


def test_long_issues_are_truncated_like_in_training(tmp_path: Path) -> None:
    short = OnnxIssueClassifier(_write_tiny_model(tmp_path / "model"), max_tokens=2)

    assert short.predict(["how how crash crash crash"]) == ["question"]


def test_classify_issue_cleans_text_and_returns_scores(classifier: OnnxIssueClassifier) -> None:
    scores = classifier.classify_issue("crash on start", "<!-- how add how add how add -->")

    assert set(scores) == set(CLASSES)
    assert max(scores, key=scores.get) == "bug"  # the template comment was stripped
