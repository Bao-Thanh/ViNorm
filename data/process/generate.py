"""Convert local ViLexNorm CSV splits without changing their text."""
import csv
import json
import re
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1]
ALIASES = {"train": {"train"}, "dev": {"dev", "valid", "val", "validation"}, "test": {"test"}}


def generate(data=DATA):
    raw = data / "raw"
    files = {}
    for path in sorted(raw.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".csv":
            continue
        tokens = set(re.split("[^a-z0-9]+", path.stem.lower()))
        matches = [name for name, aliases in ALIASES.items() if tokens & aliases]
        if len(matches) > 1:
            raise ValueError(f"Tên tệp không rõ tập: {path}")
        for name in matches:
            if name in files:
                raise ValueError(f"Trùng tập {name}: {files[name]} và {path}")
            files[name] = path

    manifest = {}
    outputs = {}
    for name in ALIASES:
        if name not in files:
            raise ValueError(f"Thiếu CSV cho tập {name} trong {raw}")
        path = files[name]
        lines = []
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = ("original", "normalized")
            if not all((reader.fieldnames or []).count(k) == 1 for k in fields):
                raise ValueError(f"{path} cần hai cột original và normalized")
            for i, row in enumerate(reader, 1):
                if None in row or any(not (row[k] or "").strip() for k in fields):
                    raise ValueError(f"{path}, dòng {reader.line_num}: dữ liệu không hợp lệ")
                pair = {"id": f"{name}-{i:06d}", **{k: row[k] for k in fields}}
                lines.append(json.dumps(pair, ensure_ascii=False))
        if not lines:
            raise ValueError(f"Tập rỗng: {path}")
        manifest[name] = {"source": path.relative_to(raw).as_posix(), "count": len(lines)}
        outputs[name + ".jsonl"] = "\n".join(lines) + "\n"

    out = data / "experiment"
    out.mkdir(parents=True, exist_ok=True)
    outputs["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    for filename, content in outputs.items():
        (out / filename).write_text(content, encoding="utf-8")
    return manifest


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        for split, info in generate().items():
            print(f"{split}: {info['count']} cặp")
        print(DATA / "experiment")
    except (ValueError, OSError, csv.Error) as error:
        sys.exit(str(error))
