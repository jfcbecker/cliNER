"""Repair Chia .txt whose per-line trailing space was stripped upstream.

The Chia .ann brat offsets were computed against text where every criterion line
ends with a single trailing space. A database/export step upstream stripped that
trailing space from ~2/3 of the .txt files, shifting every character after each
newline left by one and breaking offset alignment (drift accumulates at -1 per
line). This is not introduced by any local generation code — the split was a
byte-preserving `mv`, and all folder copies are byte-identical.

`restore_trailing_spaces` re-adds one trailing space to any non-empty line that
lacks it, realigning the .ann offsets with the text (verified: 41.7% -> 99.6%
offset-consistent across chia_without_scope). Lines that already end with a space
(the ~1/3 uncorrupted files) are left untouched, so an already-correct file is
never double-shifted. The repair is in-memory only; it does not modify files on
disk. It is a compensating heuristic — the clean fix is to export the .txt
verbatim (or recompute .ann offsets) at the source.
"""

from __future__ import annotations


def restore_trailing_spaces(text: str) -> str:
    """Re-add the stripped single trailing space on every non-empty line."""
    return "\n".join(
        line + " " if (line and not line.endswith(" ")) else line
        for line in text.split("\n")
    )
