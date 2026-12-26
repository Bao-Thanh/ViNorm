"""Shared PhoBERT preprocessing, offline inference and binary metrics."""
import argparse
import json
import sys
import unicodedata
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, PhobertTokenizer
from underthesea import word_tokenize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "experiment"
MODEL = ROOT / "checkpoints" / "phobert"
MARKER = MODEL.with_suffix(".incomplete")
METHODS = ("E0", "E1", "E2", "E3")


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return int(value)


def parser(description, inference=False):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--device", choices=["cpu", "cuda"],
                     default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--batch-size", type=positive, default=8)
    if inference:
        cli.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    return cli


def read_rows(split):
    path = DATA / (split + ".jsonl")
    if not path.exists():
        raise FileNotFoundError(f"Run data/process/generate.py first. Missing {path}")
    with path.open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty split or duplicate IDs in {path}")
    for r in rows:
        if not r["content"].strip() or r["label"] not in (0, 1):
            raise ValueError(f"Invalid record: {r['id']}")
    return rows


def keys(rows):
    return {unicodedata.normalize("NFC", " ".join(r["content"].split())) for r in rows}


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def encode(tokenizer, texts, length):
    tokens = [word_tokenize(unicodedata.normalize("NFC", s), format="text") for s in texts]
    return [
        {"input_ids": ids} for ids in tokenizer(tokens, truncation=True, max_length=length)["input_ids"]
    ]


@torch.inference_mode()
def probabilities(model, tokenizer, features, batch_size):
    model.eval()
    scores = []
    for i in range(0, len(features), batch_size):
        inputs = tokenizer.pad(features[i:i+batch_size], return_tensors="pt").to(model.device)
        logits = model(**inputs).logits
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite logits")
        scores.extend(logits.softmax(dim=-1)[:, 1].tolist())
    return scores


def metrics(labels, predictions):
    if not labels or len(labels) != len(predictions):
        raise ValueError("Empty or unpaired predictions")
    counts = [0] * 4
    for actual, pred in zip(labels, predictions):
        counts[2 * actual + pred] += 1
    tn, fp, fn, tp = counts
    f1 = 2*tp / max(1, 2*tp + fp + fn)
    clean_f1 = 2*tn / max(1, 2*tn + fp + fn)
    return dict(n=len(labels), tn=tn, fp=fp, fn=fn, tp=tp,
                accuracy=(tp+tn)/len(labels), precision=tp/max(1, tp+fp),
                recall=tp/max(1, tp+fn), f1=f1, macro_f1=(f1+clean_f1)/2,
                fpr=fp/(tn+fp) if tn+fp else None,
                fnr=fn/(tp+fn) if tp+fn else None)


class Detector:
    def __init__(self, device):
        if MARKER.exists() or not (MODEL / "selection.json").exists():
            raise RuntimeError("Run Phase 2 src/train.py to completion first")
        self.config = json.loads((MODEL / "selection.json").read_text(encoding="utf8"))
        self.tokenizer = PhobertTokenizer.from_pretrained(str(MODEL), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL, local_files_only=True).to(device).eval()

    def predict(self, texts, batch_size):
        features = encode(self.tokenizer, texts, self.config["max_length"])
        scores = probabilities(self.model, self.tokenizer, features, batch_size)
        return [dict(text=t, probability=p, prediction=int(p >= self.config["threshold"]))
                for t, p in zip(texts, scores, strict=True)]
