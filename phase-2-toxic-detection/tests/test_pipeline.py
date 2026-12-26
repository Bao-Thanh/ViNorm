"""Run all entry points offline, in an isolated project with tiny random models."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import sentencepiece as spm
from transformers import (RobertaConfig, RobertaForMaskedLM, BartphoTokenizer,
                          MBartConfig, MBartForConditionalGeneration)

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE / "src"))
from detector import metrics
from train import select


def tiny_bart(folder):
    folder.mkdir()
    spm.SentencePieceTrainer.train(sentence_iterator=iter(["mình ko mua sp", "mình không mua sản phẩm"]),
                                   model_prefix=str(folder / "sentencepiece.bpe"), vocab_size=32,
                                   hard_vocab_limit=False, minloglevel=2)
    vocab = (folder / "sentencepiece.bpe.vocab").read_text(encoding="utf8").splitlines()
    (folder / "dict.txt").write_text("\n".join(vocab[3:]), encoding="utf8")
    tok = BartphoTokenizer(str(folder/"sentencepiece.bpe.model"), str(folder/"dict.txt"))
    tok.save_pretrained(folder)
    cfg = MBartConfig(vocab_size=len(tok), d_model=16, encoder_layers=1, decoder_layers=1,
                      encoder_attention_heads=1, decoder_attention_heads=1,
                      encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=64)
    MBartForConditionalGeneration(cfg).save_pretrained(folder)


class Tests(unittest.TestCase):
    def test_metrics(self):
        result = metrics([0, 0, 1, 1], [0, 1, 0, 1])
        for key in ("accuracy", "macro_f1", "f1", "fpr", "fnr", "precision", "recall"):
            self.assertEqual(result[key], .5)
        self.assertIsNone(metrics([0], [0])["fnr"])
        self.assertRaises(ValueError, metrics, [1], [])

    def test_selection(self):
        self.assertEqual(select([0, 1], [.1, .9])["threshold"], .5)
        self.assertEqual(select([0, 1], [.2, .3])["threshold"], .3)

    def test_run_buttons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "thử nghiệm"
            phase = root / PHASE.name
            first = root / "phase-1-normalization"
            for folder in (phase, first):
                shutil.copytree(PHASE.parent / folder.name / "src", folder / "src",
                                ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(PHASE / "data/process", phase / "data/process")
            raw = phase / "data/raw/ViHOS/data"
            raw.mkdir(parents=True)
            for split in ("train", "dev", "test"):
                (raw / f"{split}.csv").write_text(
                    f"content,index_spans\nmình ko {split},[]\n{split} </script>,[0]\n", encoding="utf8")
            local = phase / "pretrained/phobert-base"
            local.mkdir(parents=True)
            (local / "vocab.txt").write_text("a 10\nb 8\n", encoding="utf8")
            (local / "bpe.codes").write_text("", encoding="utf8")
            cfg = RobertaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                                num_attention_heads=2, num_hidden_layers=1, max_position_embeddings=258)
            RobertaForMaskedLM(cfg).save_pretrained(local, safe_serialization=False)

            def run(script, *args, code=0):
                p = subprocess.run([sys.executable, str(phase/script), *args], cwd=tmp,
                                   env=dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1",
                                            CUDA_VISIBLE_DEVICES="", PYTHONIOENCODING="utf8"),
                                   capture_output=True, encoding="utf8", timeout=180)
                self.assertEqual(p.returncode, code, p.stdout + p.stderr)
                return p.stdout

            run("data/process/generate.py")
            test = phase / "data/experiment/test.jsonl"
            test.rename(test.with_suffix(".hidden"))
            run("src/train.py")
            test.with_suffix(".hidden").rename(test)
            ck = first / "checkpoints"
            (ck / "E1").mkdir(parents=True)
            (ck / "E1/dictionary.json").write_text('{"rules":{"ko":"không"}}', encoding="utf8")
            tiny_bart(ck / "E2")
            from normalize import load_normalizer
            from context_model import Selector, save_model
            (ck / "E3").mkdir()
            save_model(Selector(2), str(ck / "E3/model.safetensors"))
            (ck / "E3/config.json").write_text('{"vocab":{},"options":{}}', encoding="utf8")
            run("src/test.py")
            folder = next((phase / "results/raw/test").iterdir())
            info = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
            self.assertTrue(info["complete"])
            self.assertEqual(set(info["scores"]), {"E0", "E1", "E2", "E3"})
            self.assertEqual(len(info["model"]["history"]), 3)
            lines = (folder / "predictions.jsonl").read_text(encoding="utf8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["outputs"]["E1"]["text"], "mình không test")
            html = (folder / "report.html").read_text(encoding="utf8")
            self.assertEqual(html.count("</script>"), 1)
            if shutil.which("node"):
                subprocess.run(["node", "--check"], input=html.split("<script>")[1].split("</script>")[0],
                               encoding="utf8", check=True)
            self.assertIn("mình không", run("src/predict.py", "--text", "mình ko"))
            (ck / "E2.incomplete").touch()
            self.assertRaises(RuntimeError, load_normalizer, "E2", root=ck)
            self.assertIn("PARTIAL", run("src/test.py", "--limit", "1", code=1))
            partial = next((phase / "results/raw/test_partial").glob("*/metrics.json"))
            data = json.loads(partial.read_text(encoding="utf8"))
            self.assertEqual(set(data["scores"]), {"E0", "E1", "E3"})
            self.assertIn("E2", data["errors"])


if __name__ == "__main__":
    unittest.main()
