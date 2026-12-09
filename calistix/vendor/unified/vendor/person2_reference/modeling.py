from __future__ import annotations
from pathlib import Path
from typing import Dict, List
import json
import torch
from torch import nn
from .crf import LinearChainCRF

class ContextualNERModel(nn.Module):
    def __init__(self, backbone, num_labels: int, mode: str = "softmax", dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        hidden_size = getattr(backbone.config, "hidden_size", None) or getattr(backbone.config, "d_model", None)
        if hidden_size is None: raise ValueError("Could not determine encoder hidden size.")
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.mode = mode
        self.crf = LinearChainCRF(num_labels) if mode == "crf" else None

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.backbone(**kwargs)
        return self.classifier(self.dropout(outputs.last_hidden_state))


def load_backbone(model_name: str, revision: str = "main"):
    try:
        from transformers import AutoModel
    except ImportError as e:
        raise ImportError("Install project dependencies first: pip install -r requirements-colab.txt") from e
    return AutoModel.from_pretrained(model_name, revision=revision)


def make_model(model_name: str, labels: List[str], mode: str = "softmax", revision: str = "main"):
    backbone = load_backbone(model_name, revision=revision)
    model = ContextualNERModel(backbone, len(labels), mode=mode)
    id2label = {i: lab for i,lab in enumerate(labels)}
    label2id = {lab:i for i,lab in enumerate(labels)}
    model.backbone.config.id2label = id2label
    model.backbone.config.label2id = label2id
    return model


def save_checkpoint(model, tokenizer, output_dir, labels, meta):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(output_dir / "backbone")
    tokenizer.save_pretrained(output_dir / "tokenizer")
    payload={"classifier": model.classifier.state_dict(), "labels": labels, "mode": model.mode}
    if model.crf is not None: payload["crf"] = model.crf.state_dict()
    torch.save(payload, output_dir / "head.pt")
    (output_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
