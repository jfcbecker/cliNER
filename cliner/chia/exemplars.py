"""Build the Chia retrieval exemplar pool.

Each exemplar is one eligibility criterion + the entities found in it:

    {"text": "Age less than 14 years",
     "entities": [{"text": "Age", "entity_type": "Person"},
                  {"text": "less than 14 years", "entity_type": "Value"}],
     "inclusion": False,
     "trial_id": "NCT01639664"}

At index time only `text` is embedded; the record rides along as payload.

Each line of a Chia .txt is exactly one criterion, so text is segmented by line
and every entity is placed on the criterion containing its .ann offsets. The .txt
is first passed through `restore_trailing_spaces` (see cliner/chia/textfix.py) to
undo the upstream trailing-space stripping that otherwise breaks offset
alignment. Every entity is then *validated* against the restored text: the
characters at its offsets must equal the recorded surface text, else it is
dropped. This keeps the pool clean (no mis-placed entities) and correctly
recovers discontinuous entities (validated by joining their fragments).

Needs the `.txt` next to the `.ann` (true for chia_withpdf and chia_nopdf;
chia_without_scope now ships .txt too). Default source is
`data/chia_withpdf/trainset` (testset held out as a leakage-free eval set).

Run:
    python -m cliner.chia.exemplars
    python -m cliner.chia.exemplars --ann-dir data/chia_withpdf   # train + test
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from cliner.chia.ann_parser import parse_ann_entities
from cliner.chia.entity_types import CANONICAL_ENTITY_TYPES
from cliner.chia.textfix import restore_trailing_spaces
from cliner.schema import Exemplar, ExemplarEntity

# Repo root = .../cliNER (this file is cliner/chia/exemplars.py).
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANN_DIR = ROOT / "data/chia_withpdf/trainset"
DEFAULT_OUT = ROOT / "data/processed/chia_exemplar_pool.jsonl"


def _offset_text(spans: list[tuple[int, int]], text: str) -> str:
    """Text at an entity's offsets: fragments joined by a space (brat convention)."""
    return " ".join(text[s:e] for s, e in spans)


def build_exemplars(ann_dir: Path, canonical_only: bool = True) -> tuple[list[Exemplar], dict]:
    """Segment every section under `ann_dir` into criterion exemplars.

    The .txt is realigned with `restore_trailing_spaces`; each entity is assigned
    by offset and validated against the text — anything that still doesn't match
    is dropped, so every entity in the pool provably matches its criterion.
    """
    exemplars: list[Exemplar] = []
    n_sections = n_no_txt = n_dropped = 0
    type_counts: Counter[str] = Counter()

    for ann in sorted(ann_dir.rglob("*.ann")):
        txt_path = ann.with_suffix(".txt")
        if not txt_path.exists():
            n_no_txt += 1
            continue
        n_sections += 1

        trial_id, _, section = ann.stem.rpartition("_")
        inclusion = section == "inc"

        text = restore_trailing_spaces(txt_path.read_text(encoding="utf-8"))
        lines = text.split("\n")
        starts: list[int] = []
        pos = 0
        for line in lines:
            starts.append(pos)
            pos += len(line) + 1

        buckets: dict[int, list[tuple[int, str, str]]] = {}
        for entity in parse_ann_entities(ann):
            if canonical_only and entity.entity_type not in CANONICAL_ENTITY_TYPES:
                continue
            # validate: the characters at these offsets must be the recorded text
            if _offset_text(entity.spans, text) != entity.text:
                n_dropped += 1
                continue
            start = min(s for s, _ in entity.spans)
            idx = next(
                (i for i, ls in enumerate(starts) if ls <= start < ls + len(lines[i])),
                None,
            )
            if idx is None:
                n_dropped += 1
                continue
            buckets.setdefault(idx, []).append((start, entity.text, entity.entity_type))

        for i, line in enumerate(lines):
            if not line.strip():
                continue  # skip blank lines (e.g. trailing newline)
            ents = [ExemplarEntity(text=t, entity_type=et) for _, t, et in sorted(buckets.get(i, []))]
            type_counts.update(e.entity_type for e in ents)
            exemplars.append(
                Exemplar(text=line.rstrip(), entities=ents, inclusion=inclusion, trial_id=trial_id)
            )

    n_empty = sum(1 for ex in exemplars if not ex.entities)
    stats = {
        "ann_dir": str(ann_dir),
        "sections": n_sections,
        "sections_without_txt": n_no_txt,
        "criteria": len(exemplars),
        "criteria_without_entities": n_empty,
        "entities_in_pool": sum(type_counts.values()),
        "entities_dropped_mismatch": n_dropped,
        "canonical_only": canonical_only,
        "entity_types": dict(type_counts.most_common()),
    }
    return exemplars, stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--ann-dir", type=Path, default=DEFAULT_ANN_DIR, help="dir scanned recursively for .ann")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--include-meta",
        action="store_true",
        help="keep annotation meta/error entity types; default keeps only the 15 canonical types",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    exemplars, stats = build_exemplars(args.ann_dir, canonical_only=not args.include_meta)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for ex in exemplars:
            fh.write(ex.model_dump_json() + "\n")

    stats["output"] = str(args.out)
    args.out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(f"source                 : {args.ann_dir}")
    print(f"sections               : {stats['sections']}"
          + (f"  (skipped {stats['sections_without_txt']} without .txt)" if stats["sections_without_txt"] else ""))
    print(f"criteria (exemplars)   : {stats['criteria']}")
    print(f"  without entities     : {stats['criteria_without_entities']}")
    print(f"entities in pool       : {stats['entities_in_pool']}")
    print(f"  dropped (mismatch)   : {stats['entities_dropped_mismatch']}")
    print("\nentities per type:")
    width = max(len(t) for t in stats["entity_types"]) if stats["entity_types"] else 0
    for etype, count in stats["entity_types"].items():
        print(f"    {etype:<{width}}  {count}")
    print(f"\nwrote {len(exemplars)} exemplars -> {args.out}")


if __name__ == "__main__":
    main()
