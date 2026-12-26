"""E2: BARTpho syllable fine-tuning. The exported folder is self-contained."""
from pathlib import Path
import torch
from transformers import AutoModelForSeq2SeqLM, BartphoTokenizer
from vinorm import save_json


def components(source, device, offline):
    tok = BartphoTokenizer.from_pretrained(str(source), local_files_only=offline)
    model = AutoModelForSeq2SeqLM.from_pretrained(str(source), local_files_only=offline)
    for config in (model.config, model.generation_config):
        if config.decoder_start_token_id is None:
            config.decoder_start_token_id = tok.eos_token_id
    return tok, model.to(device)


def train_bart(train, dev, out, epochs, device, batch_size, source):
    tok, model = components(source, device, Path(source).is_dir())
    limit = min(256, model.config.max_position_embeddings)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
    best = float("inf")

    def run(rows, training):
        model.train(training)
        order = torch.randperm(len(rows)).tolist() if training else range(len(rows))
        total = tokens = 0
        for start in range(0, len(rows), batch_size):
            batch = [rows[j] for j in order[start:start+batch_size]]
            kw = dict(padding=True, truncation=True, max_length=limit, return_tensors="pt")
            x = tok([r["original"] for r in batch], **kw).to(device)
            y = tok([r["normalized"] for r in batch], **kw).input_ids.to(device)
            y[y == tok.pad_token_id] = -100
            if training:
                opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                loss = model(**x, labels=y, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite BARTpho loss")
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    opt.step()
            count = y.ne(-100).sum().item()
            total += loss.item() * count
            tokens += count
            if training and start % (200 * batch_size) == 0:
                print(f"train {start+len(batch)}/{len(rows)} loss={total/tokens:.4f}", flush=True)
        return total / tokens

    for epoch in range(1, epochs+1):
        train_loss = run(train, True)
        score = run(dev, False)
        print(f"E2 epoch {epoch}: train={train_loss:.4f} dev={score:.4f}", flush=True)
        if score < best:
            best = score
            model.save_pretrained(out, safe_serialization=True)
            tok.save_pretrained(out)
            save_json(out / "training.json", dict(source=str(source), best_epoch=epoch,
                                                  dev_loss=best, max_length=limit))


def load_bart(folder, device):
    if not (folder / "model.safetensors").exists():
        raise FileNotFoundError(f"Missing {folder}. Run train.py --method E2 first.")
    tok, model = components(folder, device, True)
    model.eval()
    limit = min(256, model.config.max_position_embeddings)

    @torch.inference_mode()
    def predict(texts):
        outputs = []
        for start in range(0, len(texts), 4):
            batch = texts[start:start+4]
            x = tok(batch, padding=True, truncation=False, return_tensors="pt").to(device)
            if x.input_ids.size(1) > model.config.max_position_embeddings:
                raise ValueError("Input exceeds BARTpho context. Split long comments first.")
            ids = model.generate(**x, max_new_tokens=limit-1, num_beams=1, do_sample=False)
            decoded = tok.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            outputs.extend(out.strip() if raw.strip() else raw for raw, out in zip(batch, decoded))
        return outputs
    return predict
