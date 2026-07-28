"""Step 8 — run the full pipeline on protocol PDFs and emit brat `.ann` with
offsets in the full-protocol text, ready for the colleague's `remap_offsets.py`
+ brateval.

Per PDF: extract text (1) -> localize (2) -> boundary (3) -> segment (4, LLM) ->
retrieve (5) -> extract (6, LLM) -> place each entity in the full-protocol text
-> write `<NCT>.txt` + `<NCT>.ann`.

Offset propagation: LLM output has normalized whitespace, the PDF text is
line-wrapped, so entities/criteria are located with a whitespace-tolerant search
that returns offsets into the exact `<NCT>.txt` we write (so the two stay
consistent).

Extractors are injected (`segment_fn`, `extract_fn`) so the offset machinery can
be validated with gold stand-ins before wiring the served LLM.

    # on Lightning, with vLLM serving + the retrieval index present:
    python -m cliner.eval.emit_system_ann --pdf-dir data/chia_withpdf/testset \
        --endpoint http://localhost:8000/v1 --model Qwen/Qwen3-8B -k 5
"""

from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cliner.pdf.boundary import narrow_to_section
from cliner.pdf.extract import Page, extract_pages
from cliner.pdf.localize import locate_eligibility

ROOT = Path(__file__).resolve().parents[2]
NCT_RE = re.compile(r"NCT\d+")


def _norm_map(text: str) -> tuple[str, list[int]]:
    """Whitespace-collapsed text + map from normalized index -> original index."""
    out: list[str] = []
    idx: list[int] = []
    prev_space = True
    for i, ch in enumerate(text):
        if ch.isspace():
            if not prev_space:
                out.append(" ")
                idx.append(i)
                prev_space = True
        else:
            out.append(ch)
            idx.append(i)
            prev_space = False
    return "".join(out), idx


def locate(full_text: str, needle: str, lo: int, hi: int) -> tuple[int, int] | None:
    """Whitespace-tolerant search for `needle` in full_text[lo:hi].

    Returns (start, end) offsets into `full_text`, or None if not found.
    """
    region = full_text[lo:hi]
    nreg, imap = _norm_map(region)
    nneedle = _norm_map(needle)[0].strip()
    if not nneedle:
        return None
    pos = nreg.find(nneedle)
    if pos == -1:
        return None
    start = lo + imap[pos]
    end = lo + imap[pos + len(nneedle) - 1] + 1
    return start, end


def _page_offsets(pages: list[Page]) -> list[int]:
    """Cumulative start offset of each page in the concatenated full text."""
    offs = [0]
    for p in pages:
        offs.append(offs[-1] + len(p.text))
    return offs


def emit_for_pdf(pdf_path, segment_fn, extract_fn, index=None, k: int = 3,
                 concurrency: int = 8) -> tuple[str, list[str], dict]:
    """Return (full_text, ann_lines, stats) for one protocol PDF.

    Extraction is the bottleneck (one LLM call per criterion), so those calls are
    fired concurrently — vLLM batches them on the GPU. Everything else (segment,
    locate, retrieve, emit) is local and stays sequential.
    """
    pages = extract_pages(pdf_path)
    full_text = "".join(p.text for p in pages)  # must match export_protocol_text
    page_off = _page_offsets(pages)

    loc = locate_eligibility(pages)
    sec = narrow_to_section(pages, loc.section_pages)

    stats = {"criteria": 0, "criteria_unplaced": 0, "entities": 0, "entities_unplaced": 0,
             "needs_review": loc.needs_review or sec.needs_review}
    if not sec.text.strip():
        return full_text, [], stats

    # search region = the located pages (+1 for the boundary page)
    lo_pg, hi_pg = min(loc.section_pages), max(loc.section_pages)
    region = (page_off[lo_pg], page_off[min(hi_pg + 2, len(pages))])

    # local prep: segment, place, retrieve — keep only criteria we can locate
    prepared = []  # (cspan, exemplars, criterion)
    for criterion in segment_fn(sec.text):
        stats["criteria"] += 1
        cspan = locate(full_text, criterion, *region)
        if cspan is None:
            stats["criteria_unplaced"] += 1
            continue
        exemplars = [ex for _, ex in index.search(criterion, k=k)] if index is not None else []
        prepared.append((cspan, exemplars, criterion))

    # extraction: the LLM calls, fired in parallel (order preserved)
    def _run(item):
        cspan, exemplars, criterion = item
        return cspan, extract_fn(criterion, exemplars)

    if concurrency > 1 and len(prepared) > 1:
        with ThreadPoolExecutor(max_workers=min(concurrency, len(prepared))) as pool:
            results = list(pool.map(_run, prepared))
    else:
        results = [_run(it) for it in prepared]

    # place each entity in the full text + emit (local, in criterion order)
    ann_lines: list[str] = []
    tid = 1
    for cspan, entities in results:
        for etext, etype in entities:
            stats["entities"] += 1
            espan = locate(full_text, etext, cspan[0], cspan[1])
            if espan is None:
                stats["entities_unplaced"] += 1
                continue
            surface = full_text[espan[0]:espan[1]].replace("\n", " ")
            ann_lines.append(f"T{tid}\t{etype} {espan[0]} {espan[1]}\t{surface}")
            tid += 1
    return full_text, ann_lines, stats


def _write(out_dir: Path, nct: str, full_text: str, ann_lines: list[str]) -> None:
    (out_dir / "txt").mkdir(parents=True, exist_ok=True)
    (out_dir / "ann").mkdir(parents=True, exist_ok=True)
    (out_dir / "txt" / f"{nct}.txt").write_text(full_text, encoding="utf-8")
    (out_dir / "ann" / f"{nct}.ann").write_text("\n".join(ann_lines) + ("\n" if ann_lines else ""), encoding="utf-8")


def _llm_fns(endpoint: str, model: str):
    """Wire the real segment/extract callables to the served Qwen3."""
    from cliner.chia.entity_types import CANONICAL_ENTITY_TYPES
    from cliner.eval.extractors import LLMExtractor
    from cliner.pdf.segment import SEGMENT_SCHEMA, segment_criteria
    from cliner.serve.vllm_client import make_generate

    seg_gen = make_generate(endpoint, model, guided_json=SEGMENT_SCHEMA, max_tokens=3072)
    # entities per criterion are short -> a tight max_tokens keeps each call cheap
    ext_gen = make_generate(endpoint, model, max_tokens=512)
    extractor = LLMExtractor(sorted(CANONICAL_ENTITY_TYPES), generate=ext_gen)
    return (lambda s: segment_criteria(s, seg_gen)), (lambda c, ex: extractor.extract(c, ex))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf-dir", type=Path, default=ROOT / "data/chia_withpdf/testset")
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/eval_system")
    ap.add_argument("--endpoint", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--index", type=Path, default=ROOT / "data/processed/exemplar_index")
    ap.add_argument("-k", type=int, default=3, help="retrieved exemplars per criterion (fewer = cheaper prompt)")
    ap.add_argument("--concurrency", type=int, default=8, help="parallel extraction requests to vLLM (batches on the GPU)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true",
                    help="re-emit protocols even if their .ann already exists (default: resume/skip)")
    a = ap.parse_args()

    from cliner.embed.index import ExemplarIndex

    segment_fn, extract_fn = _llm_fns(a.endpoint, a.model)
    index = ExemplarIndex.load(a.index)

    pdfs = sorted(p for p in a.pdf_dir.glob("*.pdf"))
    if a.limit:
        pdfs = pdfs[: a.limit]

    n_ent = n_rev = n_skip = 0
    for pdf in pdfs:
        nct = NCT_RE.search(pdf.name).group()
        if (a.out / "ann" / f"{nct}.ann").exists() and not a.overwrite:
            n_skip += 1
            continue  # resume: already emitted (use --overwrite to redo)
        try:
            full_text, ann_lines, stats = emit_for_pdf(pdf, segment_fn, extract_fn, index=index, k=a.k, concurrency=a.concurrency)
        except Exception as e:  # never let one bad PDF kill the whole run
            print(f"{nct}: ERROR {type(e).__name__}: {e}  [skipped]")
            continue
        _write(a.out, nct, full_text, ann_lines)
        n_ent += len(ann_lines)
        n_rev += bool(stats["needs_review"])
        print(f"{nct}: {stats['criteria']} criteria, {len(ann_lines)} entities"
              + (f"  [review]" if stats["needs_review"] else ""))
    print(f"\nemitted {len(pdfs) - n_skip} protocols ({n_ent} entities, {n_rev} flagged)"
          + (f", skipped {n_skip} already-done" if n_skip else "")
          + f" -> {a.out}/{{txt,ann}}")


if __name__ == "__main__":
    main()
