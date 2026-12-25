"""Train on train only, select on dev, reload the saved artifact for evaluation."""
import argparse
import hashlib
import sys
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


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--method", choices=["E1", "E2", "E3"], default="E1")
    cli.add_argument("--epochs", type=int)
    cli.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    cli.add_argument("--batch-size", type=int, default=2)
    cli.add_argument("--base-model", default="vinai/bartpho-syllable-base")
    cli.add_argument("--test", action="store_true", help="Also evaluate the selected checkpoint on test")
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if args.batch_size < 1 or (args.epochs is not None and args.epochs < 1):
        cli.error("epochs and batch-size must be positive")
    method, device = args.method, "cpu"
    if not (DATA / "train.jsonl").exists():
        cli.error("Run data/process/generate.py first")
    train, dev = read_split("train"), read_split("dev")
    out = CHECKPOINTS / method
    if method == "E1":
        fit_dictionary(train, dev, out)
    else:
        import torch
        torch.manual_seed(args.seed)
        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        if method == "E3":
            from context_model import train_context
            train_context(train, dev, out, args.epochs or 8, device)
        else:
            from bartpho import train_bart
            train_bart(train, dev, out, args.epochs or 3, device, args.batch_size, args.base_model)
    model = Normalizer(method, device=device)
    report = {"method": method, "train_count": len(train), "seed": args.seed,
              "train_sha256": hashlib.sha256((DATA / "train.jsonl").read_bytes()).hexdigest()}
    for split in (["dev", "test"] if args.test else ["dev"]):
        rows = read_split(split)
        report[split] = evaluate(rows, model.batch([r["original"] for r in rows]))
        print(split, report[split])
    save_json(out / "metrics.json", report)
    print("Saved:", out)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
