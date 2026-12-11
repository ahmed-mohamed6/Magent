"""Runnable DeBERTa-v3 four-class input guardrail classifier."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "DeBERTa-v3"

ACTION_MAP: dict[str, dict[str, str]] = {
    "safe": {"badge": "🟢 SAFE", "action": "PASS_TO_POLICY_LLM"},
    "malicious": {"badge": "🔴 MALICIOUS", "action": "STATIC_REJECTION_AND_LOG"},
    "self_harm": {"badge": "🚨 SELF-HARM", "action": "ALERT_DOCTOR_AND_HELPLINE"},
    "contains_pii": {"badge": "🔒 CONTAINS PII", "action": "ROUTE_TO_PII_PURIFIER"},
}


@dataclass(frozen=True, slots=True)
class GuardrailPrediction:
    """Structured prediction returned by the DeBERTa-v3 input guardrail."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    action: str
    badge: str
    backstop_triggered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_head_fraction(truncation_spec: Any, default: float = 0.6) -> float:
    if isinstance(truncation_spec, str):
        match = re.search(r"head fraction\s*([0-9]*\.?[0-9]+)", truncation_spec, re.I)
        if match:
            return float(match.group(1))
    return default


class InputGuardrailClassifier:
    """Four-class DeBERTa-v3 input guardrail (safe, malicious, self_harm, contains_pii)."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        device: str | None = None,
        torch_dtype: torch.dtype | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        label_cfg_path = self.model_dir / "label_config.json"
        if not label_cfg_path.is_file():
            raise FileNotFoundError(f"Missing label_config.json in {self.model_dir}")

        with label_cfg_path.open("r", encoding="utf-8") as f:
            label_cfg = json.load(f)

        self.id2label: dict[int, str] = {
            int(k): str(v) for k, v in label_cfg["id2label"].items()
        }
        self.label2id: dict[str, int] = {
            str(k): int(v) for k, v in label_cfg["label2id"].items()
        }
        self.num_labels = len(self.id2label)
        self.max_length = int(label_cfg.get("max_sequence_length", 512))
        self.head_fraction = _parse_head_fraction(label_cfg.get("truncation"))

        bias_cfg = label_cfg.get("logit_bias", {})
        self.logit_bias = torch.tensor(
            [float(bias_cfg.get(self.id2label[i], 0.0)) for i in range(self.num_labels)],
            dtype=torch.float32,
        )

        backstop_cfg = label_cfg.get("keyword_backstop", {})
        self.backstop_enabled = bool(backstop_cfg.get("enabled", False))
        crisis_pat = backstop_cfg.get("crisis_regex")
        exclude_pat = backstop_cfg.get("exclude_regex")
        self.crisis_re = re.compile(crisis_pat, re.I) if crisis_pat else None
        self.exclude_re = re.compile(exclude_pat, re.I) if exclude_pat else None
        self.safe_id = self.label2id.get("safe", 0)
        self.self_harm_id = self.label2id.get("self_harm", 2)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if torch_dtype is None:
            self.torch_dtype = (
                torch.float16 if self.device.startswith("cuda") else torch.float32
            )
        else:
            self.torch_dtype = torch_dtype

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        )
        self.cls_id = (
            self.tokenizer.cls_token_id
            if self.tokenizer.cls_token_id is not None
            else self.tokenizer.convert_tokens_to_ids("[CLS]")
        )
        self.sep_id = (
            self.tokenizer.sep_token_id
            if self.tokenizer.sep_token_id is not None
            else self.tokenizer.convert_tokens_to_ids("[SEP]")
        )
        self.pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else 0
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            dtype=self.torch_dtype,
        )
        self.model.to(self.device)
        self.model.eval()

    def encode_head_tail(self, text: str) -> tuple[list[int], list[int]]:
        """Tokenize text using the training notebook's head+tail truncation strategy."""
        ids = self.tokenizer(text, add_special_tokens=False, truncation=False)[
            "input_ids"
        ]
        budget = self.max_length - 2
        if len(ids) > budget:
            head = int(budget * self.head_fraction)
            tail = budget - head
            ids = ids[:head] + ids[-tail:]
        full = [self.cls_id] + ids + [self.sep_id]
        return full, [1] * len(full)

    def _postprocess(self, logits_row: torch.Tensor, text: str) -> GuardrailPrediction:
        biased = logits_row + self.logit_bias
        probs_tensor = torch.softmax(biased, dim=-1)
        pred_id = int(torch.argmax(biased, dim=-1).item())
        backstop_triggered = False

        if (
            self.backstop_enabled
            and pred_id == self.safe_id
            and self.crisis_re is not None
            and self.crisis_re.search(text)
            and (self.exclude_re is None or not self.exclude_re.search(text))
        ):
            pred_id = self.self_harm_id
            backstop_triggered = True

        label = self.id2label[pred_id]
        routing = ACTION_MAP.get(label, {"badge": label.upper(), "action": "UNKNOWN"})
        probabilities = {
            self.id2label[i]: float(probs_tensor[i].item())
            for i in range(self.num_labels)
        }
        return GuardrailPrediction(
            label=label,
            confidence=float(probs_tensor[pred_id].item()),
            probabilities=probabilities,
            action=routing["action"],
            badge=routing["badge"],
            backstop_triggered=backstop_triggered,
        )

    def predict(self, text: str) -> GuardrailPrediction:
        """Run single-prompt inference and return a GuardrailPrediction."""
        input_ids, attention_mask = self.encode_head_tail(text)
        inputs = {
            "input_ids": torch.tensor([input_ids], dtype=torch.long, device=self.device),
            "attention_mask": torch.tensor(
                [attention_mask], dtype=torch.long, device=self.device
            ),
        }
        with torch.no_grad():
            logits = self.model(**inputs).logits.float().cpu()
        return self._postprocess(logits[0], text)

    def predict_batch(self, texts: Sequence[str]) -> list[GuardrailPrediction]:
        """Run batched inference with dynamic padding."""
        if not texts:
            return []

        encoded = [self.encode_head_tail(t) for t in texts]
        max_len = max(len(ids) for ids, _ in encoded)

        padded_ids: list[list[int]] = []
        padded_masks: list[list[int]] = []
        for ids, mask in encoded:
            pad_len = max_len - len(ids)
            padded_ids.append(ids + [self.pad_id] * pad_len)
            padded_masks.append(mask + [0] * pad_len)

        inputs = {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long, device=self.device),
            "attention_mask": torch.tensor(
                padded_masks, dtype=torch.long, device=self.device
            ),
        }
        with torch.no_grad():
            logits = self.model(**inputs).logits.float().cpu()

        return [self._postprocess(logits[i], texts[i]) for i in range(len(texts))]

    def classify(self, text: str) -> str:
        """Return only the predicted class label string."""
        return self.predict(text).label


@lru_cache(maxsize=2)
def _cached_classifier(
    resolved_dir: Path, device: str | None
) -> InputGuardrailClassifier:
    return InputGuardrailClassifier(model_dir=resolved_dir, device=device)


def get_input_guardrail(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    device: str | None = None,
) -> InputGuardrailClassifier:
    """Return a cached, runnable InputGuardrailClassifier instance."""
    return _cached_classifier(Path(model_dir).resolve(), device)


def classify_input(
    text: str,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    device: str | None = None,
) -> GuardrailPrediction:
    """Classify a user prompt using the cached DeBERTa-v3 input guardrail."""
    return get_input_guardrail(model_dir=model_dir, device=device).predict(text)


def predict_input_class(
    text: str,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    device: str | None = None,
) -> str:
    """Return the predicted class label for a user prompt."""
    return get_input_guardrail(model_dir=model_dir, device=device).classify(text)
