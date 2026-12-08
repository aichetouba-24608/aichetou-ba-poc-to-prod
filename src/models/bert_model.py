"""Deep learning model (optional): fine-tuned DistilBERT.

Needs internet access to download the pre-trained weights from Hugging Face the first time.
A GPU (e.g. Google Colab) is recommended but CPU works (~15-30 min).
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import config


class BertTagClassifier:
    def __init__(self, params=None):
        self.params = dict(config.BERT, **(params or {}))
        self.tokenizer = None
        self.model = None
        self.labels = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _encode(self, texts):
        enc = self.tokenizer(list(texts), padding="max_length", truncation=True,
                             max_length=self.params["max_len"], return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"]

    def fit(self, train_texts, train_labels, val_texts, val_labels, seed=config.SEED):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

        torch.manual_seed(seed)
        p = self.params
        self.labels = sorted(set(train_labels))
        lab2id = {l: i for i, l in enumerate(self.labels)}
        self.tokenizer = AutoTokenizer.from_pretrained(p["pretrained"])
        self.model = AutoModelForSequenceClassification.from_pretrained(
            p["pretrained"], num_labels=len(self.labels),
            id2label=dict(enumerate(self.labels)), label2id=lab2id,
        ).to(self.device)

        ids, mask = self._encode(train_texts)
        y = torch.tensor([lab2id[l] for l in train_labels])
        loader = DataLoader(TensorDataset(ids, mask, y), batch_size=p["batch_size"], shuffle=True)
        opt = torch.optim.AdamW(self.model.parameters(), lr=p["lr"])
        steps = len(loader) * p["epochs"]
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

        best_acc, best_state = -1.0, None
        for epoch in range(p["epochs"]):
            self.model.train()
            for b_ids, b_mask, b_y in loader:
                opt.zero_grad()
                out = self.model(input_ids=b_ids.to(self.device), attention_mask=b_mask.to(self.device),
                                 labels=b_y.to(self.device))
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
            acc = float(np.mean(np.array(self.predict(val_texts)) == np.array(val_labels)))
            print(f"epoch {epoch + 1} val_acc={acc:.4f}")
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _probs(self, texts):
        self.model.eval()
        ids, mask = self._encode(texts)
        out = []
        for i in range(0, len(ids), 64):
            logits = self.model(input_ids=ids[i:i + 64].to(self.device),
                                attention_mask=mask[i:i + 64].to(self.device)).logits
            out.append(torch.softmax(logits, 1).cpu())
        return torch.cat(out).numpy()

    def predict(self, texts):
        return [self.labels[i] for i in self._probs(list(texts)).argmax(1)]

    def predict_top_k(self, texts, k=3):
        return [[(self.labels[i], float(r[i])) for i in r.argsort()[::-1][:k]] for r in self._probs(list(texts))]

    def save(self, path: Path = config.BERT_MODEL_DIR):
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, path: Path = config.BERT_MODEL_DIR):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        obj = cls()
        obj.tokenizer = AutoTokenizer.from_pretrained(path)
        obj.model = AutoModelForSequenceClassification.from_pretrained(path).to(obj.device)
        obj.labels = [obj.model.config.id2label[i] for i in range(obj.model.config.num_labels)]
        return obj
