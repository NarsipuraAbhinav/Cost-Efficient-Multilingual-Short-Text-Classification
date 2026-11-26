"""Sentence encoders + prototype matching."""
import time
import numpy as np
from config import MULTI_MODEL, EN_MODEL


class Encoders:
    def __init__(self, device="cpu"):
        from sentence_transformers import SentenceTransformer
        self.multi = SentenceTransformer(MULTI_MODEL, device=device)
        self.en = SentenceTransformer(EN_MODEL, device=device)

    @staticmethod
    def encode(model, texts, bs=64):
        return model.encode(list(texts), batch_size=bs, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)

    @staticmethod
    def latency(model, texts, n=100):
        """Mean seconds per single-example encode call (batch size 1), after warm-up."""
        texts = list(texts)[:n]
        model.encode(texts[:2], normalize_embeddings=True, show_progress_bar=False)
        t0 = time.perf_counter()
        for t in texts:
            model.encode([t], normalize_embeddings=True, show_progress_bar=False)
        return (time.perf_counter() - t0) / max(len(texts), 1)
