"""Export each protocol's full-document text — the `<NCT>.txt` the eval harness
aligns the gold snippet against.

This is the exact text our system's entity offsets index (fitz `get_text`,
concatenated over pages), so it must be produced the same way the pipeline reads
the PDF. Feeds `FULL_TXT_DIR` in the colleague's run_evaluation.sh.

    python -m cliner.eval.export_protocol_text            # testset
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[2]
NCT_RE = re.compile(r"NCT\d+")


def extract_full_text(pdf_path: str | Path) -> str:
    """Full-document text: page texts concatenated in order (offsets index this)."""
    doc = fitz.open(str(pdf_path))
    try:
        return "".join(doc[i].get_text("text") for i in range(doc.page_count))
    finally:
        doc.close()


def export_dir(pdf_dir: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        m = NCT_RE.search(pdf.name)
        if not m:
            continue
        (out_dir / f"{m.group()}.txt").write_text(extract_full_text(pdf), encoding="utf-8")
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf-dir", type=Path, default=ROOT / "data/chia_withpdf/testset")
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/eval_system/protocols_txt")
    a = ap.parse_args()
    n = export_dir(a.pdf_dir, a.out)
    print(f"exported {n} full-protocol .txt -> {a.out}")


if __name__ == "__main__":
    main()
