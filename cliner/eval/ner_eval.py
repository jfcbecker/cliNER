"""Clean-criteria NER evaluation — the extraction-step diagnostic.

Feeds each gold testset criterion to an extractor and scores predicted entities
vs gold, isolating the NER step from the PDF front-end. Entity-level micro
P/R/F1: strict (entity_type + text) and relaxed (text only, type-agnostic; the
strict→relaxed gap = typing errors). Run identically for any system for a fair
NER-only comparison.

    python -m cliner.eval.ner_eval --extractor oracle       # scorer self-check -> F1 1.0
    python -m cliner.eval.ner_eval --extractor dictionary   # no-GPU floor
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from cliner.chia.entity_types import CANONICAL_ENTITY_TYPES
from cliner.eval.extractors import DictionaryExtractor

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GOLD = ROOT / "data/processed/testset_gold_criteria.jsonl"
DEFAULT_POOL = ROOT / "data/processed/chia_exemplar_pool.jsonl"

Entity = tuple[str, str]  # (text, entity_type)


def _norm(t: str) -> str:
    return " ".join(t.split()).lower()


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score(gold_lists: list[list[Entity]], pred_lists: list[list[Entity]]) -> dict:
    e_tp = e_fp = e_fn = 0  # strict (type, text)
    r_tp = r_fp = r_fn = 0  # relaxed (text only)
    pt_tp: Counter[str] = Counter()
    pt_fp: Counter[str] = Counter()
    pt_fn: Counter[str] = Counter()
    for gold, pred in zip(gold_lists, pred_lists):
        g = Counter((et, _norm(tx)) for tx, et in gold)
        p = Counter((et, _norm(tx)) for tx, et in pred)
        inter = g & p
        for (et, _), c in inter.items():
            pt_tp[et] += c
        for (et, _), c in (p - g).items():
            pt_fp[et] += c
        for (et, _), c in (g - p).items():
            pt_fn[et] += c
        tp = sum(inter.values())
        e_tp += tp
        e_fp += sum(p.values()) - tp
        e_fn += sum(g.values()) - tp
        gt = Counter(_norm(tx) for tx, _ in gold)
        pv = Counter(_norm(tx) for tx, _ in pred)
        it = sum((gt & pv).values())
        r_tp += it
        r_fp += sum(pv.values()) - it
        r_fn += sum(gt.values()) - it
    types = sorted(set(pt_tp) | set(pt_fn))
    return {
        "strict": _prf(e_tp, e_fp, e_fn),
        "relaxed_type_agnostic": _prf(r_tp, r_fp, r_fn),
        "per_type": {t: _prf(pt_tp[t], pt_fp[t], pt_fn[t]) for t in types},
        "n_gold": e_tp + e_fn,
        "n_pred": e_tp + e_fp,
    }


def load_gold(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def evaluate(gold_criteria: list[dict], extractor, index=None, k: int = 5) -> dict:
    gold_lists, pred_lists = [], []
    for c in gold_criteria:
        gold_lists.append([(e["text"], e["entity_type"]) for e in c["entities"]])
        if "retrieved" in c:  # precomputed (no embedding model needed at run time)
            exemplars = c["retrieved"][:k]
        elif index is not None:
            exemplars = [ex for _, ex in index.search(c["text"], k=k, exclude_trial_id=c.get("trial_id"))]
        else:
            exemplars = []
        pred_lists.append(extractor.extract(c["text"], exemplars))
    return score(gold_lists, pred_lists)


def _print(tag: str, res: dict) -> None:
    sp, sr, sf = res["strict"]
    rp, rr, rf = res["relaxed_type_agnostic"]
    print(f"\n== {tag} ==  (gold {res['n_gold']}, pred {res['n_pred']})")
    print(f"  strict (type+text)      P={sp:.3f} R={sr:.3f} F1={sf:.3f}")
    print(f"  relaxed (text only)     P={rp:.3f} R={rr:.3f} F1={rf:.3f}   (gap = typing errors)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    ap.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    ap.add_argument("--extractor", choices=["oracle", "dictionary", "llm"], default="dictionary")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N criteria")
    # llm extractor (GPU seam) — served Qwen3 + retrieval index
    ap.add_argument("--endpoint", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--index", type=Path, default=ROOT / "data/processed/exemplar_index")
    ap.add_argument("-k", type=int, default=5, help="retrieved exemplars per criterion")
    a = ap.parse_args()

    gold = load_gold(a.gold)
    if a.limit:
        gold = gold[: a.limit]

    if a.extractor == "oracle":
        gl = [[(e["text"], e["entity_type"]) for e in c["entities"]] for c in gold]
        _print("oracle (gold vs gold — scorer self-check)", score(gl, gl))
    elif a.extractor == "dictionary":
        res = evaluate(gold, DictionaryExtractor(a.pool))
        _print("dictionary baseline (no-GPU floor)", res)
        top = sorted(res["per_type"].items(), key=lambda kv: -kv[1][2])[:5]
        print("  best per-type F1:", ", ".join(f"{t}={f:.2f}" for t, (_, _, f) in top))
    else:  # llm — frozen Qwen few-shot (needs the served model)
        from cliner.serve.vllm_client import make_generate
        from cliner.eval.extractors import LLMExtractor

        ext = LLMExtractor(sorted(CANONICAL_ENTITY_TYPES), generate=make_generate(a.endpoint, a.model))
        index = None
        if not (gold and "retrieved" in gold[0]):
            # only load the embedding index if retrieval wasn't precomputed
            from cliner.embed.index import ExemplarIndex

            index = ExemplarIndex.load(a.index)
        res = evaluate(gold, ext, index=index, k=a.k)
        _print(f"frozen Qwen few-shot (k={a.k}, {a.model})", res)


if __name__ == "__main__":
    main()
