"""Train on train only, select on dev, reload the saved artifact for evaluation."""
import argparse
import hashlib
import sys
import tempfile
from pathlib import Path
from vinorm import (PHASE, DATA, CHECKPOINTS, Normalizer, read_split, candidates,
                    dictionary, evaluate, save_json)


def fit_dictionary(train, dev, out):
    counts = candidates(train)
    best = float("inf")
    for threshold in (.4, .5, .6, .7, .8, .9):
        # A tie is ambiguous, so keep the source instead of using file order.
        rules = {k: v[0][0] for k, v in counts.items()
                 if v[0][1] >= threshold and (len(v) == 1 or v[0][1] > v[1][1])}
        score = evaluate(dev, [dictionary(r["original"], rules) for r in dev])["edits_after"]
        if score <= best:
            best = score
            selected = dict(threshold=threshold, rules=rules)
    save_json(out / "dictionary.json", selected)


# Run offline methods first. E2 may require a gated download.
METHODS = ("E0", "E1", "E3", "E2")
DEFAULT_EPOCHS = {"E2": 3, "E3": 8}


HUB_MODEL = "vinai/bartpho-syllable-base"
LOCAL_MODEL = PHASE / "pretrained" / "bartpho-syllable-base"


def resolve_base_model(override=None):
    """Prefer an explicit source, then a local download, then the Hub."""
    folder = Path(override).expanduser() if override else LOCAL_MODEL
    if override and not folder.is_dir():
        return override
    if not override and (not folder.exists() or
                         not any(p.name != ".gitkeep" for p in folder.iterdir())):
        return HUB_MODEL
    required = ["config.json", "dict.txt", "sentencepiece.bpe.model"]
    required.append("model.safetensors" if (folder / "model.safetensors").is_file()
                    else "pytorch_model.bin")
    missing = [f for f in required if not (folder / f).is_file() or (folder / f).stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"{folder}: thiếu hoặc rỗng {', '.join(missing)}")
    return str(folder.resolve())


def main(argv=None):
    cli = argparse.ArgumentParser()
    cli.add_argument("--method", type=str.upper, choices=("ALL", *METHODS), default="ALL")
    cli.add_argument("--epochs", type=int)
    cli.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    cli.add_argument("--batch-size", type=int, default=2)
    cli.add_argument("--base-model", help="Override local BARTpho directory or Hub ID")
    cli.add_argument("--test", action="store_true", help="Also evaluate the selected checkpoint on test")
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args(argv)
    if args.batch_size < 1 or (args.epochs is not None and args.epochs < 1):
        cli.error("epochs and batch-size must be positive")
    methods = METHODS if args.method == "ALL" else (args.method,)
    splits = ["dev", "test"] if args.test else ["dev"]
    for name in splits + ([] if args.method == "E0" else ["train"]):
        if not (DATA / f"{name}.jsonl").is_file():
            cli.error(f"Missing {name}.jsonl. Run data/process/generate.py first")
    dev = read_split("dev")
    train = [] if args.method == "E0" else read_split("train")
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    failed = {}
    for method in methods:
        print(f"\n=== {method} ===", flush=True)
        marker = CHECKPOINTS / f"{method}.incomplete"
        marker.write_text("Training incomplete", encoding="utf8")
        try:
            # Only replace the previous checkpoint after a successful offline reload.
            with tempfile.TemporaryDirectory(dir=CHECKPOINTS) as tmp:
                root = Path(tmp)
                run_method(method, args, train, dev, splits, root)
                target = CHECKPOINTS / method
                backup = root / "previous"
                if target.exists():
                    target.rename(backup)
                try:
                    (root / method).rename(target)
                except BaseException:
                    if backup.exists():
                        backup.rename(target)
                    raise
                marker.unlink()
                print("Saved:", target, flush=True)
        except Exception as exc:
            failed[method] = f"{type(exc).__name__}: {exc}"
            print(f"{method} FAILED: {failed[method]}", file=sys.stderr, flush=True)
            if method == "E2":
                print("E2 source:", args.base_model or LOCAL_MODEL, "| Hub:", HUB_MODEL)
    print("\nSummary:", " | ".join(
        f"{m}: " + ("FAILED" if m in failed else "baseline OK" if m == "E0" else "OK")
        for m in sorted(methods)))
    if failed:
        raise SystemExit(1)


def run_method(method, args, train, dev, splits, root):
    out = root / method
    device = "cpu"
    if method == "E0":
        print("Original text: evaluation only, no training.")
    elif method == "E1":
        fit_dictionary(train, dev, out)
    else:
        import torch
        torch.manual_seed(args.seed)
        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        if method == "E3":
            from context_model import train_context
            train_context(train, dev, out, args.epochs or DEFAULT_EPOCHS[method], device)
        else:
            from bartpho import train_bart
            source = resolve_base_model(args.base_model)
            print("E2 source:", source, flush=True)
            train_bart(train, dev, out, args.epochs or DEFAULT_EPOCHS[method],
                       device, args.batch_size, source)
    model = Normalizer(method, root=root, device=device)
    report = {"method": method, "train_count": 0 if method == "E0" else len(train)}
    if method != "E0":
        report["seed"] = args.seed
        report["train_sha256"] = hashlib.sha256((DATA / "train.jsonl").read_bytes()).hexdigest()
    for split in splits:
        rows = dev if split == "dev" else read_split(split)
        report[split] = evaluate(rows, model.batch([r["original"] for r in rows]))
        print(split, report[split])
    save_json(out / "metrics.json", report)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()
