"""Convert the ViHOS span CSV files to binary comment labels."""
import csv
import json
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1]


def generate(data=DATA):
    raw = data / "raw"
    manifest, outputs = {}, {}
    for split in ("train", "dev", "test"):
        files = [p for p in raw.rglob("*.csv") if p.name.lower() == split + ".csv"]
        if len(files) != 1:
            raise ValueError(f"Cần đúng một {split}.csv trong {raw}, tìm thấy {len(files)}")
        path = files[0]
        lines = []
        toxic = 0
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if any((reader.fieldnames or []).count(k) != 1 for k in ("content", "index_spans")):
                raise ValueError(f"{path} cần hai cột content và index_spans")
            for i, row in enumerate(reader, 1):
                where = f"{path}, dòng {reader.line_num}"
                content = row["content"]
                if None in row or not (content or "").strip():
                    raise ValueError(f"{where}: bình luận trống hoặc thừa cột")
                try:
                    spans = json.loads(row["index_spans"] or "")
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{where}: index_spans không đúng định dạng") from exc
                if not isinstance(spans, list) or any(type(x) is not int or x < 0 for x in spans):
                    raise ValueError(f"{where}: index_spans phải là danh sách số nguyên không âm")
                label = int(bool(spans))
                toxic += label
                item = {"id": f"{split}-{i:06d}", "content": content,
                        "index_spans": spans, "label": label}
                lines.append(json.dumps(item, ensure_ascii=False))
        if not lines:
            raise ValueError(f"Tập rỗng: {path}")
        manifest[split] = {"source": path.relative_to(raw).as_posix(), "count": len(lines),
                           "clean": len(lines) - toxic, "toxic": toxic}
        outputs[split + ".jsonl"] = "\n".join(lines) + "\n"

    out = data / "experiment"
    out.mkdir(parents=True, exist_ok=True)
    outputs["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    for name, content in outputs.items():
        (out / name).write_text(content, encoding="utf-8")
    return manifest


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        for split, info in generate().items():
            print(f"{split}: {info['count']} bình luận, {info['clean']} sạch, {info['toxic']} độc hại")
        print(DATA / "experiment")
    except (ValueError, OSError, csv.Error) as error:
        sys.exit(str(error))
