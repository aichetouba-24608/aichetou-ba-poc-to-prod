"""Tokenizer and vocabulary shared by training (PyTorch) and serving (ONNX). No torch import here."""
import re
from collections import Counter

PAD, UNK = "<pad>", "<unk>"


def tokenize(text: str):
    return re.findall(r"[a-z0-9#+.\-_]+", text.lower())


class Vocab:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, texts, min_freq=1):
        counter = Counter(tok for t in texts for tok in tokenize(t))
        words = sorted(w for w, c in counter.items() if c >= min_freq)
        return cls([PAD, UNK] + words)

    def encode(self, text, max_len):
        ids = [self.stoi.get(t, 1) for t in tokenize(text)][:max_len]
        return ids + [0] * (max_len - len(ids))

    def __len__(self):
        return len(self.itos)
