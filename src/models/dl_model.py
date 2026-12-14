"""Deep learning model: TextCNN (Kim, 2014) trained from scratch with PyTorch."""
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import config
from src.models.text_vocab import Vocab

class TextCNN(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim, num_filters, kernel_sizes, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)              # (B, E, L)
        pooled = [F.relu(conv(emb)).max(dim=2).values for conv in self.convs]
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))


class DLTagClassifier:
    def __init__(self, params=None):
        self.params = dict(config.DL, **(params or {}))
        self.vocab = None
        self.labels = None
        self.model = None

    def _tensor(self, texts):
        return torch.tensor([self.vocab.encode(t, self.params["max_len"]) for t in texts], dtype=torch.long)

    def fit(self, train_texts, train_labels, val_texts, val_labels, seed=config.SEED, verbose=True):
        torch.manual_seed(seed)
        np.random.seed(seed)
        p = self.params
        self.labels = sorted(set(train_labels))
        lab2id = {l: i for i, l in enumerate(self.labels)}
        self.vocab = Vocab.build(train_texts, p["min_word_freq"])
        self.model = TextCNN(len(self.vocab), len(self.labels), p["embed_dim"], p["num_filters"],
                             p["kernel_sizes"], p["dropout"])

        X, y = self._tensor(train_texts), torch.tensor([lab2id[l] for l in train_labels])
        Xv, yv = self._tensor(val_texts), np.array([lab2id[l] for l in val_labels])
        opt = torch.optim.Adam(self.model.parameters(), lr=p["lr"])
        best_acc, best_state, bad_epochs = -1.0, None, 0

        for epoch in range(p["epochs"]):
            self.model.train()
            perm = torch.randperm(len(X))
            total = 0.0
            for i in range(0, len(X), p["batch_size"]):
                idx = perm[i:i + p["batch_size"]]
                opt.zero_grad()
                loss = F.cross_entropy(self.model(X[idx]), y[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            val_acc = float((self._logits(Xv).argmax(1).numpy() == yv).mean())
            if verbose:
                print(f"epoch {epoch + 1:02d} loss={total / len(X):.4f} val_acc={val_acc:.4f}")
            if val_acc > best_acc:
                best_acc, best_state, bad_epochs = val_acc, copy.deepcopy(self.model.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs >= p["patience"]:
                    if verbose:
                        print("early stopping")
                    break
        self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _logits(self, X):
        self.model.eval()
        return self.model(X)

    def predict(self, texts):
        ids = self._logits(self._tensor(list(texts))).argmax(1).tolist()
        return [self.labels[i] for i in ids]

    def predict_top_k(self, texts, k=3):
        probs = F.softmax(self._logits(self._tensor(list(texts))), dim=1).numpy()
        return [[(self.labels[i], float(r[i])) for i in r.argsort()[::-1][:k]] for r in probs]

    def save(self, path: Path):
        """Save the PyTorch checkpoint (.pt) and export the network to ONNX (.onnx + .json) for the API."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.model.state_dict(), "vocab": self.vocab.itos,
                    "labels": self.labels, "params": self.params}, path)
        self.export_onnx(path)

    def export_onnx(self, path: Path):
        path = Path(path)
        self.model.eval()
        dummy = torch.zeros((1, self.params["max_len"]), dtype=torch.long)
        torch.onnx.export(self.model, (dummy,), str(path.with_suffix(".onnx")),
                          input_names=["input_ids"], output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "batch"}, "logits": {0: "batch"}},
                          dynamo=False)
        meta = {"vocab": self.vocab.itos, "labels": self.labels, "max_len": self.params["max_len"]}
        path.with_suffix(".json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: Path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(ckpt["params"])
        obj.vocab, obj.labels = Vocab(ckpt["vocab"]), ckpt["labels"]
        p = obj.params
        obj.model = TextCNN(len(obj.vocab), len(obj.labels), p["embed_dim"], p["num_filters"],
                            p["kernel_sizes"], p["dropout"])
        obj.model.load_state_dict(ckpt["state_dict"])
        obj.model.eval()
        return obj
