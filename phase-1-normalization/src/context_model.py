"""Optional CPU baseline E3: contextual selection among training-set edits."""
import json
from collections import Counter
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import save_model, load_model
from vinorm import words, restore, align, candidates, save_json, evaluate

WINDOW = 128


class Selector(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.tokens = nn.Embedding(size, 64, padding_idx=0)
        self.positions = nn.Embedding(WINDOW, 64)
        block = nn.TransformerEncoderLayer(64, 4, 128, dropout=.15, batch_first=True)
        self.encoder = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.out = nn.Linear(64, 4)

    def forward(self, x):
        pos = torch.arange(x.shape[1], device=x.device)
        vectors = self.tokens(x) + .22 * self.positions(pos)
        return self.out(self.encoder(vectors, src_key_padding_mask=x.eq(0)))


def encode(seq, vocab):
    return torch.tensor([vocab.get(t, 1) for t in seq], dtype=torch.long)


@torch.inference_mode()
def predict(model, meta, texts, device):
    model.eval()
    vocab, options = meta["vocab"], meta["options"]
    result = []
    for start in range(0, len(texts), 64):
        group = texts[start:start+64]
        seqs = [words(t) for t in group]
        chunks = [encode(seq[i:i+WINDOW], vocab) for seq in seqs for i in range(0,len(seq),WINDOW)]
        labels = []
        for i in range(0, len(chunks), 64):
            block = chunks[i:i+64]
            scores = model(pad_sequence(block, batch_first=True).to(device))
            for ids, output in zip(block, scores.cpu().tolist()):
                labels.extend(output[:len(ids)])
        cursor = iter(labels)
        for text, seq in zip(group, seqs):
            edits = []
            for token in seq:
                scores = next(cursor)
                choices = [None] + options.get(token, [])
                edits.append(choices[max(range(len(choices)), key=scores.__getitem__)])
            result.append(restore(text, edits))
    return result


def train_context(train, dev, out, epochs, device):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    freq = Counter(t for r in train for t in words(r["original"]))
    vocab = {t: i+2 for i, (t, _) in enumerate(freq.most_common(12000))}
    opts = {k: [v for v, _ in vs] for k, vs in candidates(train).items()}
    meta = dict(vocab=vocab, options=opts, architecture="selector-v1")
    samples = []
    for row in train:
        x, y = align(row)
        labels = []
        for token, target in zip(x, y):
            choices = [token] + opts.get(token, [])
            labels.append(choices.index(target) if token in opts and target in choices else -100)
        for i in range(0, len(x), WINDOW):
            tags = labels[i:i+WINDOW]
            if any(t != -100 for t in tags):
                samples.append((encode(x[i:i+WINDOW], vocab), torch.tensor(tags)))
    if not samples:
        raise ValueError("No repeated edits in training split")
    model = Selector(len(vocab)+2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    best = float("inf")
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs+1):
        model.train()
        order = torch.randperm(len(samples)).tolist()
        for i in range(0, len(order), 64):
            xs, ys = zip(*(samples[j] for j in order[i:i+64]))
            x = pad_sequence(xs, batch_first=True).to(device)
            y = pad_sequence(ys, batch_first=True, padding_value=-100).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x).transpose(1, 2), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        pred = predict(model, meta, [r["original"] for r in dev], device)
        score = evaluate(dev, pred)["edits_after"]
        print(f"E3 epoch {epoch}: dev edits={score}", flush=True)
        if score < best:
            best = score
            save_model(model, str(out / "model.safetensors"))
            save_json(out / "config.json", dict(meta, best_epoch=epoch))


def load_context(folder, device):
    meta = json.loads((folder / "config.json").read_text(encoding="utf8"))
    model = Selector(len(meta["vocab"])+2)
    load_model(model, str(folder / "model.safetensors"))
    model.to(device)
    return lambda texts: predict(model, meta, texts, device)
