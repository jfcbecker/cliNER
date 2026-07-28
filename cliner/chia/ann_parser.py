"""Parse brat-standoff `.ann` files into entities.

Chia .ann files contain three kinds of lines:
    T<id>\\t<Type> <start> <end>[;<start> <end>...]\\t<text>   -> entity
    R<id>\\t<Relation> Arg1:T.. Arg2:T..                         -> relation
    *  \\tOR T.. T.. ..                                          -> OR-group

Only entity (`T`) lines are parsed here. Relations and OR-groups are the Chia
relations layer, which is out of scope for this POC (flat entities only), so
they are skipped.

Discontinuous entities encode multiple fragments separated by `;`, e.g.
    T19\\tCondition 331 356;368 376\\tmajor impairment of renal function
"""

from __future__ import annotations

from pathlib import Path

from cliner.schema import ChiaEntity, Span


def parse_entity_line(line: str) -> ChiaEntity | None:
    """Parse a single `.ann` line; return None for non-entity/malformed lines."""
    if not line.startswith("T"):
        return None
    # maxsplit=2 keeps any (unexpected) tab inside the surface text intact.
    parts = line.rstrip("\n").split("\t", 2)
    if len(parts) < 3:
        return None
    ann_id, type_offsets, text = parts

    try:
        entity_type, offset_str = type_offsets.split(" ", 1)
    except ValueError:
        return None

    spans: list[Span] = []
    for fragment in offset_str.split(";"):
        nums = fragment.split()
        if len(nums) != 2:
            return None  # malformed offsets -> drop the whole entity
        spans.append((int(nums[0]), int(nums[1])))
    if not spans:
        return None

    return ChiaEntity(ann_id=ann_id, entity_type=entity_type, text=text, spans=spans)


def parse_ann_entities(path: str | Path) -> list[ChiaEntity]:
    """Parse all entity (`T`) annotations from a brat `.ann` file."""
    text = Path(path).read_text(encoding="utf-8")
    entities = [parse_entity_line(line) for line in text.splitlines()]
    return [e for e in entities if e is not None]
