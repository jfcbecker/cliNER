"""Chia entity-type vocabulary.

Chia annotations use two disjoint families of `T`-line labels:

1. The 15 canonical *clinical* entity types (Kury et al. 2020) — the real
   semantic targets for extraction. (This is the "Without Scope" corpus, so the
   `Scope` construct is absent by design.)

2. Annotation *meta / error* categories the annotators used to mark spans that
   could not be represented as a normal entity (parsing/grammar errors,
   non-queryable text, post-eligibility notes, etc.). These are artifacts of the
   annotation process, not clinical entities, and should not enter the gazetteer.

The gazetteer keeps only family (1) by default (see `--include-meta`).
"""

from __future__ import annotations

CANONICAL_ENTITY_TYPES: frozenset[str] = frozenset(
    {
        "Condition",
        "Drug",
        "Procedure",
        "Measurement",
        "Temporal",
        "Value",
        "Qualifier",
        "Negation",
        "Person",
        "Observation",
        "Device",
        "Visit",
        "Multiplier",
        "Mood",
        "Reference_point",
    }
)


def is_canonical(entity_type: str) -> bool:
    return entity_type in CANONICAL_ENTITY_TYPES
