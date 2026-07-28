"""Precompute top-k retrieved exemplars per gold criterion.

Run this ONCE where the embedding model works (locally / myenv), then commit the
output. The LLM eval then reads the retrieved exemplars straight from the file,
so the (Lightning) client needs **no** embedding model at run time — only
`openai`. Sidesteps sentence-transformers / torchcodec / numpy issues client-side
and makes runs reproducible.

Bakes a `retrieved` field (list of exemplar payloads) into each record, with the
same-trial leakage guard applied.

    python -m cliner.eval.precompute_retrieval           # testset gold, k=8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cliner.embed.index import ExemplarIndex

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GOLD = ROOT / "data/processed/testset_gold_criteria.jsonl"
DEFAULT_INDEX = ROOT / "data/processed/exemplar_index"
DEFAULT_OUT = ROOT / "data/processed/testset_gold_criteria.retrieved.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("-k", type=int, default=8, help="exemplars to store per criterion")
    a = ap.parse_args()

    index = ExemplarIndex.load(a.index)
    rows = [json.loads(line) for line in a.gold.read_text(encoding="utf-8").splitlines() if line.strip()]

    with a.out.open("w", encoding="utf-8") as fh:
        for c in rows:
            hits = index.search(c["text"], k=a.k, exclude_trial_id=c.get("trial_id"))
            # store only what the prompt needs (text + entities), plus trial_id for audit
            c["retrieved"] = [
                {"text": ex["text"], "entities": ex["entities"], "trial_id": ex.get("trial_id")}
                for _, ex in hits
            ]
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"wrote {len(rows)} criteria with top-{a.k} retrieved exemplars -> {a.out}")
    print(f"backend: {index.meta['backend']} ({index.meta['model']})")


if __name__ == "__main__":
    main()
