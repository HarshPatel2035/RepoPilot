"""LoRA fine-tuning of a small transformer (DistilRoBERTa) for issue classification.

LoRA freezes the pretrained weights and trains small low-rank matrices added to the attention
layers, plus the classification head: ~1% of the parameters, so it trains fast on a laptop GPU.
"""

import logging
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from repopilot.classifier.data import CLASSES
from repopilot.classifier.metrics import score

log = logging.getLogger(__name__)

LABEL_TO_ID = {label: i for i, label in enumerate(CLASSES)}


@dataclass(frozen=True)
class LoraConfig:
    base_model: str = "distilroberta-base"
    max_length: int = 256  # tokens; issues are truncated to 2,000 chars (~500 tokens) anyway
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.1
    learning_rate: float = 5e-4
    epochs: int = 3
    batch_size: int = 16
    seed: int = 13


def batches(items: list[Any], size: int) -> Iterator[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class LoraClassifier:
    """Base model + LoRA adapter, with a predict() that matches the baseline's."""

    def __init__(self, model: Any, tokenizer: Any, config: LoraConfig, device: str) -> None:
        self.model, self.tokenizer, self.config, self.device = model, tokenizer, config, device

    def predict(self, texts: list[str]) -> list[str]:
        import torch

        self.model.eval()
        labels: list[str] = []
        with torch.no_grad():
            for chunk in batches(texts, 32):
                inputs = self._encode(chunk)
                ids = self.model(**inputs).logits.argmax(dim=-1).tolist()
                labels.extend(CLASSES[i] for i in ids)
        return labels

    def _encode(self, texts: list[str]) -> Any:
        encoded = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.config.max_length,
            padding=True,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in encoded.items()}


def train_lora(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    out_dir: Path,
    config: LoraConfig = LoraConfig(),  # noqa: B008 - frozen dataclass, safe as a default
) -> tuple[LoraClassifier, dict[str, Any]]:
    """Train, keep the epoch with the best val macro-F1 (early stopping), save the adapter."""
    import torch
    from peft import LoraConfig as PeftLoraConfig
    from peft import TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(config.seed)
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    base = AutoModelForSequenceClassification.from_pretrained(
        config.base_model, num_labels=len(CLASSES)
    )
    model = get_peft_model(
        base,
        PeftLoraConfig(
            task_type=TaskType.SEQ_CLS,  # also trains the new classification head
            r=config.rank,
            lora_alpha=config.alpha,
            lora_dropout=config.dropout,
        ),
    ).to(device)
    trainable, total = model.get_nb_trainable_parameters()
    classifier = LoraClassifier(model, tokenizer, config, device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=config.learning_rate
    )
    generator = torch.Generator().manual_seed(config.seed)
    val_f1_by_epoch: list[float] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=generator).tolist()
        for step, chunk in enumerate(batches([train[i] for i in order], config.batch_size)):
            inputs = classifier._encode([r["text"] for r in chunk])
            targets = torch.tensor([LABEL_TO_ID[r["label"]] for r in chunk], device=device)
            loss = model(**inputs, labels=targets).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if step % 50 == 0:
                log.info("epoch %d step %d loss %.4f", epoch, step, loss.item())
        val_f1 = score([r["label"] for r in val], classifier.predict([r["text"] for r in val]))
        val_f1_by_epoch.append(val_f1["macro_f1"])
        log.info("epoch %d val macro-F1 %.4f", epoch, val_f1["macro_f1"])
        if val_f1["macro_f1"] == max(val_f1_by_epoch):
            model.save_pretrained(out_dir)  # adapter + head only, a few MB
            tokenizer.save_pretrained(out_dir)

    best_epoch = val_f1_by_epoch.index(max(val_f1_by_epoch)) + 1
    if best_epoch != config.epochs:  # reload the best epoch's weights
        classifier = load_lora(out_dir, config, device)
    info = {
        **asdict(config),
        "best_epoch": best_epoch,
        "val_macro_f1_by_epoch": val_f1_by_epoch,
        "trainable_params": trainable,
        "total_params": total,
        "device": device,
    }
    return classifier, info


def load_lora(
    adapter_dir: Path, config: LoraConfig, device: str, attn_implementation: str | None = None
) -> LoraClassifier:
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    extra = {"attn_implementation": attn_implementation} if attn_implementation else {}
    base = AutoModelForSequenceClassification.from_pretrained(
        config.base_model, num_labels=len(CLASSES), **extra
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir)).to(device)
    return LoraClassifier(model, AutoTokenizer.from_pretrained(str(adapter_dir)), config, device)


def export_onnx(
    adapter_dir: Path,
    out_dir: Path,
    quantize: bool = False,
    config: LoraConfig = LoraConfig(),  # noqa: B008 - frozen dataclass, safe as a default
) -> Path:
    """Merge LoRA into the base model and export to ONNX; optionally quantise weights to int8.

    Writes model.onnx + tokenizer.json, the two files the API's OnnxIssueClassifier loads.
    """
    import shutil
    import tempfile

    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    # "eager" attention traces cleanly; the default SDPA path bakes the example's length into
    # the mask logic, which made the exported graph slow and length-dependent.
    classifier = load_lora(adapter_dir, config, "cpu", attn_implementation="eager")
    merged = classifier.model.merge_and_unload().eval()  # plain model, LoRA folded in
    sample = classifier.tokenizer(["example issue"], return_tensors="pt")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        fp32 = Path(tmp) / "model.fp32.onnx"
        torch.onnx.export(
            merged,
            (sample["input_ids"], sample["attention_mask"]),
            str(fp32),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "tokens"},
                "attention_mask": {0: "batch", 1: "tokens"},
                "logits": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
        if quantize:
            quantize_dynamic(str(fp32), str(out_dir / "model.onnx"), weight_type=QuantType.QInt8)
        else:
            shutil.move(str(fp32), out_dir / "model.onnx")
    classifier.tokenizer.backend_tokenizer.save(str(out_dir / "tokenizer.json"))
    return out_dir
