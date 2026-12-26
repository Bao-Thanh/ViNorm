"""Fine-tune one binary PhoBERT classifier using original train and dev only."""
import random
import torch
from transformers import AutoModelForSequenceClassification, PhobertTokenizer, set_seed

from detector import (ROOT, MODEL, MARKER, encode, keys, metrics, parser, positive,
                      probabilities, read_rows, write_json)

EPOCHS = 3
HUB = "vinai/phobert-base"
LOCAL = ROOT / "pretrained" / "phobert-base"


def source():
    if not LOCAL.exists() or not any(p.name != ".gitkeep" for p in LOCAL.iterdir()):
        return HUB
    missing = [f for f in ("config.json", "vocab.txt", "bpe.codes") if not (LOCAL/f).is_file()]
    if not any((LOCAL/f).is_file() for f in ("model.safetensors", "pytorch_model.bin")):
        missing.append("model.safetensors or pytorch_model.bin")
    if missing:
        raise FileNotFoundError(f"{LOCAL}: missing {', '.join(missing)}")
    return str(LOCAL)


def select(labels, scores):
    trials = []
    for i in range(5, 100, 5):
        threshold = i/100
        result = metrics(labels, [int(p >= threshold) for p in scores])
        trials.append(dict(threshold=threshold, **result))
    return max(trials, key=lambda r: (r["macro_f1"], -abs(r["threshold"]-.5)))


def main():
    cli = parser(__doc__)
    cli.add_argument("--epochs", type=positive, default=EPOCHS)
    cli.add_argument("--max-length", type=positive, default=128)
    cli.add_argument("--lr", type=float, default=2e-5)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if not 4 <= args.max_length <= 256 or not 0 < args.lr < 1:
        cli.error("Use max-length 4..256 and 0 < lr < 1")
    set_seed(args.seed)
    train, dev = read_rows("train"), read_rows("dev")
    overlap = len(keys(train) & keys(dev))
    print(f"Train {len(train)} | dev {len(dev)} | shared texts {overlap} | {args.device}")
    if overlap:
        print("WARNING: check overlapping texts before reporting results.")
    if any({r["label"] for r in rows} != {0, 1} for rows in (train, dev)):
        raise ValueError("Both classes are required in train and dev")
    path = source()
    print("PhoBERT:", path, flush=True)
    tokenizer = PhobertTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=2, id2label={0: "clean", 1: "toxic"},
        label2id={"clean": 0, "toxic": 1}).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print("Segmenting train and dev...", flush=True)
    x, dx = [encode(tokenizer, [r["content"] for r in rows], args.max_length)
             for rows in (train, dev)]
    dy = [r["label"] for r in dev]
    MODEL.mkdir(parents=True, exist_ok=True)
    MARKER.touch()
    best, history = None, []
    order = list(range(len(x)))
    for epoch in range(1, args.epochs+1):
        model.train()
        random.shuffle(order)
        total = 0
        for start in range(0, len(order), args.batch_size):
            ids = order[start:start+args.batch_size]
            batch = tokenizer.pad([x[i] for i in ids], return_tensors="pt").to(args.device)
            labels = torch.tensor([train[i]["label"] for i in ids], device=args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(ids)
            if start % (100*args.batch_size) == 0:
                print(f"Epoch {epoch}/{args.epochs} | {start+len(ids)}/{len(x)} | loss {loss.item():.4f}", flush=True)
        trial = select(dy, probabilities(model, tokenizer, dx, args.batch_size))
        trial.update(epoch=epoch, train_loss=total/len(x))
        history.append(trial)
        print(f"Dev Macro-F1 {trial['macro_f1']:.4f} | threshold {trial['threshold']}", flush=True)
        if best is None or trial["macro_f1"] > best["macro_f1"]:
            best = trial
            model.save_pretrained(MODEL, safe_serialization=True)
            tokenizer.save_pretrained(str(MODEL))
    write_json(MODEL / "selection.json", dict(**vars(args), source=path, best=best,
               threshold=best["threshold"], history=history, train_dev_overlap=overlap))
    MARKER.unlink()
    print(f"Best epoch {best['epoch']} | saved {MODEL}")


if __name__ == "__main__":
    main()
