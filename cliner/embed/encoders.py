"""Text encoders for the exemplar index.

Only the exemplar `text` is encoded. Two interchangeable backends:

- ``SbertEncoder`` — dense SBERT (``all-mpnet-base-v2``), the CLAUDE.md default.
  Uses ``sentence-transformers`` if installed, otherwise a ``transformers``
  mean-pooling fallback (both yield the same vectors). Needs a one-time ~420 MB
  model download.
- ``TfidfEncoder`` — sklearn TF-IDF. Zero download, runs offline immediately; a
  valid retriever per CLAUDE.md and handy for smoke-testing the retrieval flow.

Both return an ``(N, dim)`` float32 array whose rows are L2-normalized, so
cosine similarity is a plain dot product.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Sequence

import numpy as np

DEFAULT_SBERT_MODEL = "sentence-transformers/all-mpnet-base-v2"


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    return (matrix / norms).astype("float32")


class SbertEncoder:
    """Dense sentence embeddings from an SBERT model."""

    backend = "sbert"

    def __init__(self, model_name: str = DEFAULT_SBERT_MODEL, batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._st = None  # sentence-transformers model, if available
        self._hf = None  # (tokenizer, model) transformers fallback
        self._dim: int | None = None
        self._load()

    def _load(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(self.model_name)
            self._dim = self._st.get_sentence_embedding_dimension()
        except Exception:
            # sentence-transformers missing OR broken (e.g. its torchcodec/ffmpeg
            # import fails) -> fall back to the transformers mean-pooling path.
            import torch  # noqa: F401
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModel.from_pretrained(self.model_name)
            model.eval()
            self._hf = (tokenizer, model)
            self._dim = model.config.hidden_size

    @property
    def dim(self) -> int:
        assert self._dim is not None
        return self._dim

    @staticmethod
    def _mean_pool(last_hidden, attention_mask):
        import torch

        mask = attention_mask.unsqueeze(-1).float()
        summed = (last_hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if self._st is not None:
            vectors = self._st.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=len(texts) > 512,
            )
            return vectors.astype("float32")

        import torch

        tokenizer, model = self._hf
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                enc = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
                out = model(**enc)
                emb = self._mean_pool(out.last_hidden_state, enc["attention_mask"])
                chunks.append(emb.cpu().numpy())
        return _l2_normalize(np.vstack(chunks))

    # SBERT has no fitted state to persist — the model name (in meta.json) is enough.
    def save(self, out_dir: Path) -> None:  # noqa: D401 - symmetry with TfidfEncoder
        pass

    @classmethod
    def load(cls, meta: dict, out_dir: Path) -> "SbertEncoder":
        return cls(model_name=meta["model"])


class TfidfEncoder:
    """Sparse TF-IDF vectors densified to a fixed-width, L2-normalized matrix."""

    backend = "tfidf"

    def __init__(self, max_features: int = 4096):
        from sklearn.feature_extraction.text import TfidfVectorizer

        # norm="l2" (default) makes each row unit-length -> cosine == dot product.
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
        self._fitted = False

    @property
    def dim(self) -> int:
        return len(self.vectorizer.vocabulary_)

    def fit(self, texts: Sequence[str]) -> None:
        self.vectorizer.fit(list(texts))
        self._fitted = True

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self.vectorizer.transform(list(texts)).toarray().astype("float32")

    def save(self, out_dir: Path) -> None:
        (out_dir / "vectorizer.pkl").write_bytes(pickle.dumps(self.vectorizer))

    @classmethod
    def load(cls, meta: dict, out_dir: Path) -> "TfidfEncoder":
        enc = cls.__new__(cls)
        enc.vectorizer = pickle.loads((out_dir / "vectorizer.pkl").read_bytes())
        enc._fitted = True
        return enc


def make_encoder(backend: str, model: str = DEFAULT_SBERT_MODEL, max_features: int = 4096):
    if backend == "sbert":
        return SbertEncoder(model_name=model)
    if backend == "tfidf":
        return TfidfEncoder(max_features=max_features)
    raise ValueError(f"unknown backend: {backend!r} (expected 'sbert' or 'tfidf')")


def load_encoder(meta: dict, out_dir: Path):
    return {"sbert": SbertEncoder, "tfidf": TfidfEncoder}[meta["backend"]].load(meta, out_dir)
