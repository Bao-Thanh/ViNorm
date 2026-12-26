"""Load Phase 1 offline and produce paired ViHOS inputs without changing originals."""
import argparse
import json
from pathlib import Path
import sys

PHASE = Path(__file__).resolve().parents[1]
sys.path.append(str(PHASE.parent / "phase-1-normalization" / "src"))
from vinorm import Normalizer, CHECKPOINTS


def load_normalizer(method, root=CHECKPOINTS, device="cpu"):
    marker = Path(root) / f"{method}.incomplete"
    if method != "E0" and marker.exists():
        raise RuntimeError(f"Phase 1 incomplete: {marker}")
    return Normalizer(method, root=root, device=device)


def prepare(path, methods, device="cpu", root=CHECKPOINTS):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    original = [r["content"] for r in rows]
    result = [dict(id=r["id"], label=r["label"], E0=r["content"]) for r in rows]
    for method in dict.fromkeys(methods):
        if method == "E0":
            continue
        predictions = load_normalizer(method, root=root, device=device).batch(original)
        for row, prediction in zip(result, predictions, strict=True):
            row[method] = prediction
    output = path.with_name(path.stem + "_normalized.jsonl")
    tmp = output.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as stream:
        for row in result:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(output)
    return output


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8")
    cli = argparse.ArgumentParser()
    cli.add_argument("--methods", nargs="+", choices=["E0", "E1", "E2", "E3"], default=["E1"])
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    cli.add_argument("--text")
    args = cli.parse_args()
    if args.text is not None:
        print("E0", args.text)
        for method in dict.fromkeys(args.methods):
            if method != "E0":
                print(method, load_normalizer(method, device=args.device)(args.text))
    else:
        print(prepare(PHASE / "data" / "experiment" / (args.split + ".jsonl"),
                      args.methods, args.device))
