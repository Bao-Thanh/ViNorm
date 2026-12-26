"""Evaluate paired ViHOS inputs and export a local, interactive report."""
import json
from datetime import datetime

from compare import compare
from detector import ROOT, METHODS, keys, metrics, parser, positive, read_rows, write_json
from report import render


def summarize(rows, results, seconds):
    labels = [r["label"] for r in rows]
    baseline = [r["prediction"] for r in results["E0"]]
    scores = {}
    for method, outputs in results.items():
        preds = [r["prediction"] for r in outputs]
        score = metrics(labels, preds)
        score.update(
            fixed=sum(a != y == b for a, y, b in zip(baseline, labels, preds, strict=True)),
            broken=sum(a == y != b for a, y, b in zip(baseline, labels, preds, strict=True)),
            changed=sum(r["content"] != o["text"] for r, o in zip(rows, outputs, strict=True)),
            seconds=seconds[method])
        scores[method] = score
        score["delta_pp"] = 100*(score["macro_f1"] - scores["E0"]["macro_f1"])
        print(f"{method} Macro-F1 {score['macro_f1']:.2%} | fixed {score['fixed']} | broken {score['broken']}")
    return scores


def main():
    cli = parser(__doc__, inference=True)
    cli.add_argument("--limit", type=positive)
    cli.add_argument("--split", choices=["dev", "test"], default="test")
    args = cli.parse_args()
    rows = read_rows(args.split)[:args.limit]
    seen = keys(rows)
    overlaps = {name: len(seen & keys(read_rows(name))) for name in ("train", "dev")
                if name != args.split}
    if any(overlaps.values()):
        print("WARNING: shared texts with other splits", overlaps)
    config, results, errors, seconds = compare([r["content"] for r in rows], args)
    scores = summarize(rows, results, seconds)
    paired = [dict(id=r["id"], label=r["label"],
                   outputs={m: out[i] for m, out in results.items()}) for i, r in enumerate(rows)]
    complete = not errors and set(results) == set(METHODS) and args.limit is None
    name = args.split if complete else args.split + "_partial"
    folder = ROOT / "results" / "raw" / name / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    info = dict(split=args.split, complete=complete, limit=args.limit, device=args.device,
                batch_size=args.batch_size, model=config, overlap=overlaps, scores=scores, errors=errors)
    write_json(folder / "metrics.json", info)
    with (folder / "predictions.jsonl").open("w", encoding="utf8") as f:
        for item in paired:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    report = folder / "report.html"
    report.write_text(render(info, paired), encoding="utf8")
    print("Report:", report)
    if errors:
        print("PARTIAL: failed methods:", ", ".join(errors))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
