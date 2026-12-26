"""Evaluate saved Phase 1 checkpoints offline, with a local browser report."""
import argparse
import json
import sys
from html import escape
from pathlib import Path

from vinorm import CHECKPOINTS, DATA, PHASE, Normalizer, evaluate, save_json

FILES = {"E0": (), "E1": ("dictionary.json",),
         "E2": ("config.json", "model.safetensors", "dict.txt", "sentencepiece.bpe.model"),
         "E3": ("config.json", "model.safetensors")}


def load_test(path):
    rows, seen = [], set()
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu {path}. Chạy python data/process/generate.py trước.")
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Dòng {line_no}: JSON không hợp lệ") from exc
            for key in ("id", "original", "normalized"):
                if not isinstance(row, dict) or not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"Dòng {line_no}: thiếu hoặc sai trường {key}")
            if row["id"] in seen:
                raise ValueError(f"Dòng {line_no}: ID trùng {row['id']}")
            seen.add(row["id"])
            rows.append(row)
    if not rows:
        raise ValueError(f"Tập test rỗng: {path}")
    return rows


def predict_method(rows, method, root, device):
    if method != "E0" and (root / f"{method}.incomplete").exists():
        raise RuntimeError(f"Lần train {method} chưa hoàn tất. Hãy chạy lại train.py --method {method}.")
    missing = [name for name in FILES[method] if not (root / method / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu {', '.join(missing)} trong {root / method}")
    if device == "auto" and method in ("E2", "E3"):
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Normalizer(method, root=root, device=device)
    return model.batch([row["original"] for row in rows])


def run(rows, methods, root, device):
    scores, predictions, errors = {}, {}, {}
    for method in methods:
        print(f"Đang đánh giá {method} trên {len(rows)} câu...", flush=True)
        try:
            outputs = predict_method(rows, method, root, device)
            stats = evaluate(rows, outputs)
        except Exception as exc:
            errors[method] = f"{type(exc).__name__}: {exc}"
            print(f"{method} FAILED: {errors[method]}", file=sys.stderr, flush=True)
            continue
        predictions[method] = outputs
        scores[method] = stats
        print(f"{method} | Khớp câu: {stats['exact_match_pct']}% | "
              f"Phép sửa: {stats['edits_before']} -> {stats['edits_after']} | "
              f"Giảm (%): {stats['edit_reduction_pct'] if stats['edit_reduction_pct'] is not None else 'N/A'}")
    return scores, predictions, errors


def report(rows, scores, predictions, errors):
    parts = ['''<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ViNorm · Kiểm tra chuẩn hóa</title>
<style>
body{font:16px/1.5 system-ui;color:#162944;background:#f3f6fb;margin:3%}
h1{font-size:clamp(22px,3vw,36px);margin:.3em 0}
table{width:100%;border-collapse:collapse;background:white;margin:1em 0}
td,th{padding:12px;text-align:left;vertical-align:top;border-bottom:1px solid #dce3ef}
td{white-space:pre-wrap;overflow-wrap:anywhere;min-width:105px}
th{background:#18375e;color:white} .scroll{overflow:auto}
.good{background:#e4f7ed;color:#125a43}.bad{background:#fff1e9;color:#8a3514}
input,select{font:inherit;padding:.55em;border:1px solid #b3bfce;border-radius:6px;max-width:95%}
small{color:#36558d;font-weight:700}label{display:inline-block;margin:5px}
</style><small>ViNorm-Toxicity &nbsp; / &nbsp; PHASE 1</small>
<h1>Kiểm tra chuẩn hóa bình luận</h1>''',
             f'<b>{len(rows):,} câu</b> · E0 giữ nguyên · E1 từ điển · E2 BARTpho · E3 Transformer nhỏ',
             '<div class="scroll"><table><tr><th>Phương pháp</th><th>Khớp câu</th>'
             '<th>Phép sửa trước → sau</th><th>Mức giảm</th><th>Câu thay đổi</th></tr>']
    for m in sorted(scores.keys() | errors.keys()):
        if m in errors:
            parts.append(f'<tr class="bad"><td>{m}</td><td colspan="4">Chưa đánh giá · {escape(errors[m])}</td></tr>')
            continue
        s = scores[m]
        reduction = "—" if s["edit_reduction_pct"] is None else f"{s['edit_reduction_pct']:.2f}%"
        parts.append(f"<tr><td>{m}</td><td>{s['exact_match_pct']:.2f}%</td>"
                     f"<td>{s['edits_before']} → {s['edits_after']}</td><td>{reduction}</td>"
                     f"<td>{s['changed']}</td></tr>")
    parts.append('''</table></div><p>So sánh với câu chuẩn sau khi tách theo khoảng trắng.
Mức giảm dựa trên tổng khoảng cách Levenshtein theo token. Bảng trên tính cho toàn bộ lần chạy.</p>
<label>Tìm <input id="query" placeholder="ID hoặc từ khóa"></label>
<label>Hiển thị <select id="filter"><option value="">Tất cả</option>''')
    for m in scores:
        parts.append(f'<option value="{m}">{m} chưa khớp</option>')
    parts.append('</select></label> <span id="count"></span><div class="scroll"><table><thead>'
                 '<tr><th>ID</th><th>Câu gốc</th><th>Câu chuẩn</th>')
    for m in scores:
        parts.append(f"<th>{m}</th>")
    parts.append('</tr></thead><tbody id="cases">')
    for i, row in enumerate(rows):
        gold = row["normalized"].split()
        errors = [m for m in scores if predictions[m][i].split() != gold]
        parts.append(f'<tr data-errors="{" ".join(errors)}">')
        for key in ("id", "original", "normalized"):
            parts.append(f'<td>{escape(row[key])}</td>')
        for m in scores:
            color, label = ("bad", "✗") if m in errors else ("good", "✓")
            parts.append(f'<td class="{color}">{label} {escape(predictions[m][i])}</td>')
        parts.append("</tr>")
    parts.append('''</tbody></table></div><script>
const q=document.getElementById("query"), f=document.getElementById("filter");
const cases=Array.from(document.getElementById("cases").rows);
function update(){
 let shown=0, term=q.value.toLowerCase().trim();
 for(const row of cases){
   row.hidden=(f.value!=="" && !row.dataset.errors.split(" ").includes(f.value))
       || !row.textContent.toLowerCase().includes(term);
   if(!row.hidden) shown++;
 }
 document.getElementById("count").textContent=shown+" / "+cases.length+" câu";
}
q.oninput=f.onchange=update; update();
</script></html>''')
    return "".join(parts)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--method", "--methods", dest="methods", nargs="+", type=str.upper, choices=FILES)
    cli.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    cli.add_argument("--limit", type=int, help="Chỉ dự đoán N dòng đầu")
    cli.add_argument("--check-only", action="store_true", help="Chỉ kiểm tra cấu trúc tệp")
    cli.add_argument("--file", type=Path, default=DATA / "test.jsonl")
    args = cli.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        cli.error("--limit phải lớn hơn 0")
    try:
        rows = load_test(args.file)
        print(f"Đã kiểm tra {len(rows)} dòng hợp lệ trong {args.file}")
        if args.check_only:
            return
        methods = list(dict.fromkeys(args.methods or FILES))
        rows = rows[:args.limit]
        scores, predictions, errors = run(rows, methods, CHECKPOINTS, args.device)
        out = PHASE / "results" / "raw" / ("preview" if args.limit else "test") / "-".join(methods)
        save_json(out / "metrics.json", {"source": str(args.file), "methods": scores, "errors": errors})
        page = out / "report.html"
        page.write_text(report(rows, scores, predictions, errors), encoding="utf8")
        print("Mở báo cáo:", page)
        print("Summary:", " | ".join(f"{m}: {'FAILED' if m in errors else 'OK'}" for m in methods))
        if errors:
            raise SystemExit(1)
    except (OSError, ValueError, ImportError, RuntimeError, KeyError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf8")
    main()
