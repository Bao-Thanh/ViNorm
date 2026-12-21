import json
import tempfile
import unittest
from pathlib import Path

from generate import generate


class TestViHOS(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        for name in ("train", "dev", "test"):
            sub = "Test_data" if name == "test" else "Span_Extraction_based_version"
            path = self.data / "raw" / sub / (name + ".csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(',content,index_spans\n0,"Chậm, nhưng ổn",[]\n1,Ngu quá,"[0, 1, 2]"\n',
                            encoding="utf-8-sig")
        self.test_csv = self.data / "raw/Test_data/test.csv"

    def test_labels(self):
        counts = generate(self.data)
        for split in ("train", "dev", "test"):
            self.assertEqual(counts[split]["toxic"], 1)
            self.assertEqual(counts[split]["clean"], 1)
            path = self.data / "experiment" / (split + ".jsonl")
            a, b = map(json.loads, path.read_text(encoding="utf-8").splitlines())
            self.assertEqual((a["content"], a["label"]), ("Chậm, nhưng ổn", 0))
            self.assertEqual((b["index_spans"], b["label"]), ([0, 1, 2], 1))

    def test_duplicate(self):
        (self.data / "raw/test.csv").touch()
        with self.assertRaisesRegex(ValueError, "test.csv"):
            generate(self.data)

    def test_invalid(self):
        for spans in ('null', '', '[-1]', '[true]', 'abc'):
            self.test_csv.write_text(f"content,index_spans\nABC,{spans}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "index_spans"):
                generate(self.data)
            self.assertFalse((self.data / "experiment").exists())

    def test_wrong_dataset(self):
        self.test_csv.write_text("original,normalized\nko,khong\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "content"):
            generate(self.data)
