"""Build and query the offline exemplar index (pipeline step 5, offline stage).

Embeds each exemplar's `text` once and stores it next to the full record, so
retrieval returns `(similarity, exemplar_payload)`. With only a few thousand
exemplars this is a brute-force cosine search in NumPy — no FAISS needed.

Index directory layout (default `data/processed/exemplar_index/`):
    embeddings.npy   float32 (N, dim), L2-normalized
    pool.jsonl       the N exemplar payloads, aligned row-for-row
    meta.json        {backend, model, dim, count, ...}
    vectorizer.pkl   (tfidf backend only)

Run:
    # build (SBERT default — needs the model download)
    python -m cliner.embed.index build
    # build with TF-IDF (zero download, runs offline now)
    python -m cliner.embed.index build --backend tfidf
    # query it
    python -m cliner.embed.index search "history of brain metastases" -k 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cliner.embed.encoders import load_encoder, make_encoder

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POOL = ROOT / "data/processed/chia_exemplar_pool.jsonl"
DEFAULT_INDEX_DIR = ROOT / "data/processed/exemplar_index"


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_index(
    pool_path: Path = DEFAULT_POOL,
    out_dir: Path = DEFAULT_INDEX_DIR,
    backend: str = "sbert",
    model: str = "sentence-transformers/all-mpnet-base-v2",
    max_features: int = 4096,
) -> dict:
    """Embed the pool's `text` fields and persist a queryable index."""
    payloads = _read_jsonl(pool_path)
    texts = [p["text"] for p in payloads]

    encoder = make_encoder(backend, model=model, max_features=max_features)
    if hasattr(encoder, "fit"):
        encoder.fit(texts)  # TF-IDF learns its vocabulary from the pool
    embeddings = encoder.encode(texts)  # (N, dim), L2-normalized

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", embeddings)
    with (out_dir / "pool.jsonl").open("w", encoding="utf-8") as fh:
        for p in payloads:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    encoder.save(out_dir)

    meta = {
        "backend": backend,
        "model": model if backend == "sbert" else "tfidf",
        "dim": int(embeddings.shape[1]),
        "count": int(embeddings.shape[0]),
        "normalized": True,
        "pool": str(pool_path),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


class ExemplarIndex:
    """Loaded index: normalized embeddings + aligned payloads + a query encoder."""

    def __init__(self, embeddings: np.ndarray, payloads: list[dict], encoder, meta: dict):
        self.embeddings = embeddings
        self.payloads = payloads
        self.encoder = encoder
        self.meta = meta

    @classmethod
    def load(cls, index_dir: Path = DEFAULT_INDEX_DIR) -> "ExemplarIndex":
        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        embeddings = np.load(index_dir / "embeddings.npy")
        payloads = _read_jsonl(index_dir / "pool.jsonl")
        encoder = load_encoder(meta, index_dir)
        return cls(embeddings, payloads, encoder, meta)

    def search(
        self, query: str, k: int = 5, exclude_trial_id: str | None = None
    ) -> list[tuple[float, dict]]:
        """Return the top-k (cosine_score, exemplar) for `query`.

        `exclude_trial_id` drops exemplars from that trial — the leakage guard
        that lets you retrieve for a test criterion without pulling same-trial
        near-duplicates.
        """
        q = self.encoder.encode([query])[0]
        scores = self.embeddings @ q  # cosine (both sides L2-normalized)
        if exclude_trial_id is not None:
            mask = np.array([p.get("trial_id") == exclude_trial_id for p in self.payloads])
            scores = np.where(mask, -np.inf, scores)
        k = min(k, len(self.payloads))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(float(scores[i]), self.payloads[i]) for i in top]


def _cmd_build(args: argparse.Namespace) -> None:
    meta = build_index(
        pool_path=args.pool,
        out_dir=args.out,
        backend=args.backend,
        model=args.model,
        max_features=args.max_features,
    )
    print(f"backend : {meta['backend']}  ({meta['model']})")
    print(f"vectors : {meta['count']} x {meta['dim']}  (L2-normalized)")
    print(f"index   : {args.out}")


def _cmd_search(args: argparse.Namespace) -> None:
    index = ExemplarIndex.load(args.index)
    hits = index.search(args.query, k=args.k, exclude_trial_id=args.exclude_trial_id)
    print(f'query: {args.query!r}   (backend={index.meta["backend"]})\n')
    for rank, (score, ex) in enumerate(hits, 1):
        kind = "inc" if ex.get("inclusion") else "exc"
        ents = ", ".join(f'{e["text"]}[{e["entity_type"]}]' for e in ex["entities"]) or "—"
        print(f"{rank}. {score:.3f}  [{kind} {ex.get('trial_id')}]  {ex['text']}")
        print(f"     entities: {ents}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="embed the pool and write the index")
    b.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    b.add_argument("--out", type=Path, default=DEFAULT_INDEX_DIR)
    b.add_argument("--backend", choices=["sbert", "tfidf"], default="sbert")
    b.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
    b.add_argument("--max-features", type=int, default=4096, help="tfidf vocabulary cap")
    b.set_defaults(func=_cmd_build)

    s = sub.add_parser("search", help="query the index")
    s.add_argument("query")
    s.add_argument("--index", type=Path, default=DEFAULT_INDEX_DIR)
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--exclude-trial-id", default=None, help="drop exemplars from this trial (leakage guard)")
    s.set_defaults(func=_cmd_search)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
