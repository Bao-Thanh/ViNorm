import json
import tempfile
import unittest
from pathlib import Path

from generate import generate


class TestGenerate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.raw = self.data / "raw" / "ViLexNorm"
        self.raw.mkdir(parents=True)
        for name in ("train", "valid", "test"):
            (self.raw / f"{name}.csv").write_text(
                f'original,normalized\n"{name}, ko DH-082","{name}, không DH-082"\n',
                encoding="utf-8-sig",
            )

    def test_splits_and_unicode(self):
        manifest = generate(self.data)
        self.assertEqual(set(manifest), {"train", "dev", "test"})
        out = self.data / "experiment"
        self.assertEqual(json.loads((out / "manifest.json").read_text("utf-8")), manifest)
        pair = json.loads((out / "dev.jsonl").read_text("utf-8"))
        self.assertEqual(pair["normalized"], "valid, không DH-082")

    def test_missing(self):
        (self.raw / "valid.csv").unlink()
        with self.assertRaisesRegex(ValueError, "dev"):
            generate(self.data)

    def test_duplicate(self):
        (self.raw / "dev.csv").touch()
        with self.assertRaisesRegex(ValueError, "Trùng"):
            generate(self.data)

    def test_invalid_keeps_previous(self):
        generate(self.data)
        previous = self.data / "experiment" / "train.jsonl"
        previous.write_text("previous", encoding="utf-8")
        (self.raw / "test.csv").write_text("a,b\n1,2", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "original"):
            generate(self.data)
        self.assertEqual(previous.read_text("utf-8"), "previous")
