import json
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

    def test_bart_offline(self):
        # Exercise the real seq2seq API on a tiny random mBART, never a released checkpoint.
        import sentencepiece as spm
        import torch
        from transformers import BartphoTokenizer, MBartConfig, MBartForConditionalGeneration
        from bartpho import train_bart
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
        MBartForConditionalGeneration(cfg).save_pretrained(tiny)
        train_bart(self.data, self.data, self.root / "E2", 1, "cpu", 2, tiny)
        self.assertEqual(len(Normalizer("E2", self.root).batch(["ko", "mua"])), 2)
