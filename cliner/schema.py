"""Data models for the Chia corpus and the retrieval exemplar pool.

`ChiaEntity` is the faithful per-mention parse of a brat `T` line (it may be
*discontinuous* — several span fragments). `Exemplar` is one eligibility
criterion plus the entities found in it — the unit stored in the retrieval
index. Only the criterion `text` is embedded; the entities (and inclusion /
trial_id) are metadata payload that ride along on the same index entry and are
returned when the vector is retrieved.
"""

from __future__ import annotations

from pydantic import BaseModel

# A single brat character-offset fragment: (start, end), end-exclusive.
Span = tuple[int, int]


class ChiaEntity(BaseModel):
    """One brat text-bound annotation (a `T` line) from a .ann file."""

    ann_id: str  # brat id, e.g. "T3" — kept for traceability back to the .ann
    entity_type: str  # Condition, Drug, Procedure, Measurement, Value, ...
    text: str  # surface text as recorded in the .ann
    spans: list[Span]  # >1 fragment => discontinuous entity

    @property
    def start(self) -> int:
        return min(s for s, _ in self.spans)

    @property
    def discontinuous(self) -> bool:
        return len(self.spans) > 1


class ExemplarEntity(BaseModel):
    """An entity as it appears inside an exemplar — text + type only.

    Character offsets are dropped here: the exemplar is a few-shot demonstration
    of `criterion text -> entities`, and the prompt only needs the surface text
    and its type.
    """

    text: str
    entity_type: str


class Exemplar(BaseModel):
    """One eligibility criterion + its gold entities — one retrieval index entry.

    `text` is the criterion string and the ONLY field that gets embedded. The
    rest is metadata payload returned on retrieval.
    """

    text: str  # criterion text — the field that gets embedded
    entities: list[ExemplarEntity]  # payload: gold entities in this criterion
    inclusion: bool  # True for inclusion criteria, False for exclusion
    trial_id: str  # ClinicalTrials.gov NCT id
