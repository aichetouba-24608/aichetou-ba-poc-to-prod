"""Serve the TextCNN in production with ONNX Runtime (no PyTorch needed).

Training saves two things for a deep learning model:
  - aichetou_ba_dl_vN.pt    the PyTorch checkpoint (weights + vocab), to retrain or fine-tune later
  - aichetou_ba_dl_vN.onnx  the exported network, light and fast, used by the API
  - aichetou_ba_dl_vN.json  vocabulary, labels and max length needed to prepare the input
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.models.text_vocab import Vocab


class DLOnnxPredictor:
    def __init__(self, session, vocab, labels, max_len):
        self.session, self.vocab, self.labels, self.max_len = session, vocab, labels, max_len

    @classmethod
    def load(cls, checkpoint_path: Path):
        checkpoint_path = Path(checkpoint_path)
        meta = json.loads(checkpoint_path.with_suffix(".json").read_text())
        session = ort.InferenceSession(str(checkpoint_path.with_suffix(".onnx")),
                                       providers=["CPUExecutionProvider"])
        return cls(session, Vocab(meta["vocab"]), meta["labels"], meta["max_len"])

    def _probs(self, texts):
        ids = np.array([self.vocab.encode(t, self.max_len) for t in texts], dtype=np.int64)
        logits = self.session.run(None, {"input_ids": ids})[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, texts):
        return [self.labels[i] for i in self._probs(list(texts)).argmax(1)]

    def predict_top_k(self, texts, k=3):
        return [[(self.labels[i], float(r[i])) for i in r.argsort()[::-1][:k]] for r in self._probs(list(texts))]
