import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import train
from pathlib import Path

from train import fit_dictionary
from vinorm import PHASE, Normalizer, align, distance, evaluate

sys.path.insert(0, str(PHASE.parent / "phase-2-toxic-detection" / "src"))
from normalize import prepare


class TestNormalization(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = [{"original": "mình ko mua sp", "normalized": "mình không mua sản phẩm"}] * 3

    def test_default_run_all_and_preserve_failed_checkpoint(self):
        data = self.root / "data"
        data.mkdir()
        (data / "train.jsonl").write_text("fixture")
        checkpoints = self.root / "checkpoints"
        (checkpoints / "E2").mkdir(parents=True)
        old = checkpoints / "E2" / "original"
        old.write_text("saved")
        with patch.object(train, "DATA", data), patch.object(train, "CHECKPOINTS", checkpoints), \
             patch.object(train, "read_split", return_value=self.data), \
             patch("bartpho.train_bart", side_effect=OSError("offline")) as bart, \
             patch.object(train, "DEFAULT_EPOCHS", {"E2": 3, "E3": 1}):
            (data / "dev.jsonl").touch()
            with self.assertRaises(SystemExit) as status:
                train.main([])
            self.assertEqual(status.exception.code, 1)
            bart.assert_called_once()
        for method in ("E0", "E1", "E3"):
            stats = json.loads((checkpoints / method / "metrics.json").read_text())
            self.assertIn("dev", stats)
            self.assertNotIn("test", stats)
        self.assertEqual(old.read_text(), "saved")

    def test_alignment(self):
        self.assertEqual(align(self.data[0])[1], ["mình", "không", "mua", "sản phẩm"])

    def test_e1_round_trip(self):
        fit_dictionary(self.data, self.data, self.root / "E1")
        norm = Normalizer("E1", self.root)
        self.assertEqual(norm.batch(["Ko  mua sp!", "", "koko"]), ["Không  mua sản phẩm!", "", "koko"])
        self.assertEqual(Normalizer("E0", self.root)("Ko."), "Ko.")

    def test_tied_expansions_preserve_input(self):
        rows = [dict(original="sp", normalized=v) for v in ("sư phạm", "sản phẩm")] * 3
        fit_dictionary(rows, rows, self.root / "E1")
        self.assertEqual(Normalizer("E1", self.root)("mua sp"), "mua sp")

    def test_validation_not_in_rules(self):
        fit_dictionary(self.data, [{"original": "dc", "normalized": "được"}]*10, self.root / "E1")
        self.assertEqual(Normalizer("E1", self.root)("dc"), "dc")

    def test_paired_io(self):
        fit_dictionary(self.data, self.data, self.root / "E1")
        path = self.root / "dev.jsonl"
        raw = '{"id":"dev-1","content":"ko","label":0,"index_spans":[]}'
        path.write_text(raw, encoding="utf8")
        out = prepare(path, ["E1"], root=self.root)
        self.assertEqual(json.loads(out.read_text(encoding="utf8")),
                         dict(id="dev-1", label=0, E0="ko", E1="không"))
        self.assertEqual(path.read_text(encoding="utf8"), raw)

    def test_metrics(self):
        self.assertEqual(distance("a b".split(), "a c d".split()), 2)
        self.assertEqual(evaluate(self.data, ["mình không mua sản phẩm"]*3)["edit_reduction_pct"], 100)
        self.assertIsNone(evaluate([dict(original="a", normalized="a")], ["b"])["edit_reduction_pct"])

    def test_missing_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            Normalizer("E1", self.root)

    def test_context(self):
        from context_model import train_context
        train_context(self.data, self.data, self.root / "E3", 1, "cpu")
        norm = Normalizer("E3", self.root)
        self.assertEqual(norm.batch(["", "a"*5, " ".join(["mua"]*140)]),
                         ["", "aaaaa", " ".join(["mua"]*140)])
        self.assertEqual(norm("ko"), norm.batch(["ko"])[0])

    def test_local_source_resolution(self):
        local = self.root / "pretrained"
        local.mkdir()
        (local / ".gitkeep").touch()
        with patch.object(train, "LOCAL_MODEL", local):
            self.assertEqual(train.resolve_base_model(), train.HUB_MODEL)
            (local / "config.json").write_text("{}")
            with self.assertRaisesRegex(FileNotFoundError, "pytorch_model.bin"):
                train.resolve_base_model()
            self.assertEqual(train.resolve_base_model("custom/model"), "custom/model")

    def test_bart_offline(self):
        # Exercise the real seq2seq API on a tiny random mBART, never a released checkpoint.
        import sentencepiece as spm
        import torch
        from transformers import BartphoTokenizer, MBartConfig, MBartForConditionalGeneration
        torch.set_num_threads(1)
        tiny = self.root / "tiny"
        tiny.mkdir()
        spm.SentencePieceTrainer.train(sentence_iterator=iter(["mình ko mua sp", "mình không mua sản phẩm"]),
                                       model_prefix=str(tiny / "sentencepiece.bpe"), vocab_size=32,
                                       hard_vocab_limit=False, minloglevel=2)
        vocab = (tiny / "sentencepiece.bpe.vocab").read_text(encoding="utf8").splitlines()
        (tiny / "dict.txt").write_text("\n".join(vocab[3:]), encoding="utf8")
        tok = BartphoTokenizer(str(tiny/"sentencepiece.bpe.model"), str(tiny/"dict.txt"))
        tok.save_pretrained(tiny)
        cfg = MBartConfig(vocab_size=len(tok), d_model=16, encoder_layers=1, decoder_layers=1,
                          encoder_attention_heads=1, decoder_attention_heads=1,
                          decoder_ffn_dim=32, encoder_ffn_dim=32, max_position_embeddings=32)
        MBartForConditionalGeneration(cfg).save_pretrained(tiny, safe_serialization=False)
        # Simulate the four manual downloads and both VS Code Run buttons.
        phase = self.root / "thử nghiệm phase 1"
        src = phase / "src"
        shutil.copytree(PHASE / "src", src, ignore=shutil.ignore_patterns("__pycache__"))
        folder = phase / "pretrained" / "bartpho-syllable-base"
        folder.mkdir(parents=True)
        for name in ("pytorch_model.bin", "config.json", "dict.txt", "sentencepiece.bpe.model"):
            shutil.copyfile(tiny / name, folder / name)
        data = phase / "data" / "experiment"
        data.mkdir(parents=True)
        for split in ("train", "dev", "test"):
            lines = [json.dumps(dict(row, id=f"{split}-{i}")) for i, row in enumerate(self.data)]
            (data / f"{split}.jsonl").write_text("\n".join(lines), encoding="utf8")

        def run_script(script, expected=0):
            proc = subprocess.run([sys.executable, str(src / script)], cwd=self.root,
                                  env=dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1",
                                           CUDA_VISIBLE_DEVICES=""),
                                  capture_output=True, encoding="utf8", errors="replace")
            self.assertEqual(proc.returncode, expected, proc.stdout + proc.stderr)

        run_script("train.py")
        run_script("test.py")
        result = phase / "results" / "raw" / "test" / "E0-E1-E2-E3"
        metrics = result / "metrics.json"
        scores = json.loads(metrics.read_text(encoding="utf8"))
        self.assertEqual(set(scores["methods"]), {"E0", "E1", "E2", "E3"})
        self.assertFalse(scores["errors"])
        for method in scores["methods"]:
            self.assertEqual(scores["methods"][method]["count"], 3)
        (phase / "checkpoints" / "E2.incomplete").touch()
        run_script("test.py", 1)
        scores = json.loads(metrics.read_text(encoding="utf8"))
        self.assertEqual(set(scores["errors"]), {"E2"})
        self.assertEqual(set(scores["methods"]), {"E0", "E1", "E3"})
        self.assertIn("Chưa đánh giá", (result / "report.html").read_text(encoding="utf8"))
