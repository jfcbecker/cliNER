"""Prepare the canonical evaluation gold for the shared end-to-end comparison.

The raw Chia testset .txt has its per-line trailing spaces stripped upstream, so
the .ann offsets don't line up with it (~28% consistent — see
cliner/chia/textfix.py). Feeding those raw files to brateval would break `exact`
scoring for *both* systems. This produces a gold set that is offset-self-
consistent and safe to score against:

  1. restore the trailing spaces so the original .ann offsets are valid again,
  2. keep only the 15 canonical Chia entity types (meta/error labels dropped),
  3. drop any entity that still doesn't verify against the restored text
     (contiguous: exact slice; discontinuous: fragments joined by a space),

The .ann offsets are NOT modified — restoring the .txt recreates the coordinate
system the offsets were authored against.

Outputs (default data/processed/eval_gold/):
    txt/<NCT>_{inc,exc}.txt   restored, offset-consistent gold text (GOLD_TXT_DIR)
    ann/<NCT>_{inc,exc}.ann   cleaned, verified gold entities        (GOLD_ANN_DIR)

    python -m cliner.eval.prepare_gold                       # testset
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from cliner.chia.ann_parser import parse_ann_entities
from cliner.chia.entity_types import CANONICAL_ENTITY_TYPES
from cliner.chia.textfix import restore_trailing_spaces

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SRC = ROOT / "data/chia_withpdf/testset"
DEFAULT_OUT = ROOT / "data/processed/eval_gold"


def _offset_text(spans: list[tuple[int, int]], text: str) -> str:
    return " ".join(text[s:e] for s, e in spans)


def prepare_gold(src_dir: Path, out_dir: Path, canonical_only: bool = True) -> dict:
    txt_out, ann_out = out_dir / "txt", out_dir / "ann"
    txt_out.mkdir(parents=True, exist_ok=True)
    ann_out.mkdir(parents=True, exist_ok=True)

    n_files = n_total = n_kept = n_dropped = n_discont = 0
    per_type: Counter[str] = Counter()

    for ann in sorted(src_dir.glob("*.ann")):
        txt = ann.with_suffix(".txt")
        if not txt.exists():
            continue
        n_files += 1
        restored = restore_trailing_spaces(txt.read_text(encoding="utf-8"))
        (txt_out / txt.name).write_text(restored, encoding="utf-8")

        lines: list[str] = []
        for e in parse_ann_entities(ann):
            if canonical_only and e.entity_type not in CANONICAL_ENTITY_TYPES:
                continue
            n_total += 1
            if _offset_text(e.spans, restored) != e.text:
                n_dropped += 1
                continue
            n_kept += 1
            n_discont += len(e.spans) > 1
            per_type[e.entity_type] += 1
            span_str = ";".join(f"{s} {en}" for s, en in e.spans)
            lines.append(f"{e.ann_id}\t{e.entity_type} {span_str}\t{e.text}")

        (ann_out / ann.name).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    return {
        "files": n_files,
        "entities_total": n_total,
        "kept": n_kept,
        "dropped_mismatch": n_dropped,
        "discontinuous": n_discont,
        "per_type": dict(per_type.most_common()),
        "gold_txt": str(txt_out),
        "gold_ann": str(ann_out),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--include-meta", action="store_true", help="keep meta/error entity types too")
    a = ap.parse_args()
    s = prepare_gold(a.src, a.out, canonical_only=not a.include_meta)
    print(f"gold source         : {a.src}")
    print(f"files (inc+exc)     : {s['files']}")
    print(f"entities total      : {s['entities_total']}")
    print(f"  kept (verified)   : {s['kept']}  ({s['discontinuous']} discontinuous)")
    print(f"  dropped (mismatch): {s['dropped_mismatch']}")
    print(f"gold txt -> {s['gold_txt']}")
    print(f"gold ann -> {s['gold_ann']}")


if __name__ == "__main__":
    main()
