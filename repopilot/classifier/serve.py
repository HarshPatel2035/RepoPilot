"""Serve the issue classifier with ONNX Runtime + `tokenizers`.

Both already ship with fastembed, so the API image needs no PyTorch. The model is the LoRA
model merged into DistilRoBERTa and exported in fp32 (see `export_onnx`).
"""

from pathlib import Path

import numpy as np

from repopilot.classifier.data import CLASSES, clean_issue_text

MODEL_FILE = "model.onnx"
TOKENIZER_FILE = "tokenizer.json"
MAX_TOKENS = 256  # must match training (LoraConfig.max_length)
BATCH = 32  # bounds memory when scoring many issues at once


class OnnxIssueClassifier:
    def __init__(self, model_dir: Path, max_tokens: int = MAX_TOKENS) -> None:
        import onnxruntime
        from tokenizers import Tokenizer

        self._session = onnxruntime.InferenceSession(
            str(model_dir / MODEL_FILE), providers=["CPUExecutionProvider"]
        )
        tokenizer = Tokenizer.from_file(str(model_dir / TOKENIZER_FILE))
        tokenizer.enable_truncation(max_tokens)
        pad_id = tokenizer.token_to_id("<pad>")
        tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")  # noqa: S106 - not a secret
        self._tokenizer = tokenizer

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Rows are texts, columns are CLASSES; each row sums to 1."""
        if not texts:
            return np.zeros((0, len(CLASSES)), dtype=np.float32)
        return np.concatenate(
            [self._proba(texts[i : i + BATCH]) for i in range(0, len(texts), BATCH)]
        )

    def _proba(self, texts: list[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
        }
        logits = self._session.run(["logits"], inputs)[0]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))  # stable softmax
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, texts: list[str]) -> list[str]:
        return [CLASSES[i] for i in self.predict_proba(texts).argmax(axis=1)]

    def classify_issue(self, title: str, body: str | None) -> dict[str, float]:
        """Scores per class for one issue, cleaned exactly like the training data."""
        probs = self.predict_proba([clean_issue_text(title, body)])[0]
        return {cls: round(float(p), 4) for cls, p in zip(CLASSES, probs, strict=True)}
