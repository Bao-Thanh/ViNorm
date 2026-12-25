"""Offline Phase 1 interface. E0/E1 require only the Python standard library."""
import json
import os
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
CHECKPOINTS = PHASE / "checkpoints"
DATA = PHASE / "data" / "experiment"
TOKEN = re.compile(r"\w+|[^\w\s]")


def read_split(name, folder=DATA):
    with (folder / f"{name}.jsonl").open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, path)


def words(text):
    return TOKEN.findall(text.lower())


def align(pair):
    """Extract unambiguous 1:1 and 1:N edits. Ignore unresolved blocks."""
    x, y = words(pair["original"]), words(pair["normalized"])
    labels = [None] * len(x)
    for tag, a, b, c, d in SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
        if tag == "equal" or (tag == "replace" and b-a == d-c):
            labels[a:b] = y[c:d]
        elif tag == "replace" and b-a == 1 and d-c <= 4:
            labels[a] = " ".join(y[c:d])
    return x, labels


def candidates(rows, minimum=2):
    counts = defaultdict(Counter)
    total = Counter()
    for row in rows:
        x, y = align(row)
        total.update(x)
        for src, dst in zip(x, y):
            if dst and src != dst and src.isalpha() and all(w.isalpha() for w in dst.split()):
                counts[src][dst] += 1
    return {key: [(value, n / total[key]) for value, n in cnt.most_common(3)
                  if n >= minimum] for key, cnt in counts.items()
            if max(cnt.values()) >= minimum}


def restore(text, replacements):
    matches = list(TOKEN.finditer(text))
    if len(matches) != len(replacements):
        raise ValueError("Token alignment failed")
    pieces, last = [], 0
    for m, replacement in zip(matches, replacements):
        if not replacement:
            continue
        if m.group()[0].isupper() and m.start() == 0:
            replacement = replacement[0].upper() + replacement[1:]
        pieces.extend((text[last:m.start()], replacement))
        last = m.end()
    return "".join(pieces) + text[last:]


def dictionary(text, mapping):
    return restore(text, [mapping.get(m.group().lower()) for m in TOKEN.finditer(text)])


def distance(a, b):
    # Token-level Levenshtein with linear memory.
    prev = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        curr = [i]
        for j, right in enumerate(b, 1):
            curr.append(min(prev[j]+1, curr[-1]+1, prev[j-1]+(left != right)))
        prev = curr
    return prev[-1]


def evaluate(rows, predictions):
    if not rows or len(predictions) != len(rows):
        raise ValueError("Prediction count mismatch or empty split")
    before = after = exact = changed = 0
    for row, output in zip(rows, predictions):
        original, target = row["original"], row["normalized"]
        gold = target.split()
        before += distance(original.split(), gold)
        after += distance(output.split(), gold)
        exact += output.split() == gold
        changed += original != output
    return dict(count=len(rows), edits_before=before, edits_after=after,
                edit_reduction_pct=round(100*(before-after)/before, 3) if before else None,
                exact_match_pct=round(100*exact/len(rows), 3), changed=changed)


class Normalizer:
    def __init__(self, method="E1", root=CHECKPOINTS, device="cpu"):
        self.method = method.upper()
        root = Path(root)
        if self.method == "E0":
            self.predict = list
        elif self.method == "E1":
            rules = json.loads((root / "E1" / "dictionary.json").read_text(encoding="utf8"))["rules"]
            self.predict = lambda texts: [dictionary(t, rules) for t in texts]
        elif self.method == "E2":
            from bartpho import load_bart
            self.predict = load_bart(root / "E2", device)
        elif self.method == "E3":
            from context_model import load_context
            self.predict = load_context(root / "E3", device)
        else:
            raise ValueError("Use E0, E1, E2 or E3")

    def batch(self, texts):
        texts = list(texts)
        if any(not isinstance(t, str) for t in texts):
            raise TypeError("Expected strings")
        return self.predict(texts)

    def __call__(self, text):
        return self.batch([text])[0]
