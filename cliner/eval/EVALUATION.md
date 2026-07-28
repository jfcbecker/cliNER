# Shared evaluation standard

Head-to-head, end-to-end comparison on the Chia **testset**, both systems going
**PDF → entities**:

- **Colleague:** BioBERTa (eligibility paragraph) → **fine-tuned** Qwen (NER)
- **This repo:** TF-IDF localize+boundary → LLM segment → retrieve exemplars →
  **frozen** Qwen extract (few-shot, no fine-tuning)

Same testset, same gold, same scorer → one comparable **entity-level F1**.

## Locked decisions
| Choice | Decision |
|---|---|
| Entity types | **Canonical 15 only** (Chia clinical types; meta/error labels dropped) |
| Span match | **Exact + relaxed/overlap**, both reported (exact primary) |
| Discontinuous entities | **Kept** in gold (108, ~5%) |
| Metric | micro-averaged Precision / Recall / **F1**, plus per-type |

## Gold
Offset-consistent, canonical-15, discontinuous-kept — 2,150 entities over 100
inc/exc files. The raw Chia testset `.txt` has upstream trailing-space stripping
that breaks `.ann` alignment (27.6% consistent); prep restores it → 100%.

```bash
python -m cliner.eval.prepare_gold
# -> data/processed/eval_gold/txt/  (GOLD_TXT_DIR)
# -> data/processed/eval_gold/ann/  (GOLD_ANN_DIR)
```

## What each system submits
Per test protocol, matched by `NCT` id:
- `<NCT>.txt` — the **full-protocol text the system ran on** (its own extraction)
- `<NCT>.ann` — brat T-lines, entity offsets **in that text**, **canonical Chia
  type names**: `T1⟶Condition 123 456⟶brain metastases`

## Scoring (colleague's harness)
`remap_offsets.py` aligns each gold snippet into the system's full-protocol text
and translates the system offsets into gold-snippet coordinates (dropping
entities outside the eligibility region), then **brateval** compares spans+types.

```bash
# run_evaluation.sh config:
FULL_TXT_DIR=<system>/txt/      FULL_ANN_DIR=<system>/ann/
GOLD_TXT_DIR=data/processed/eval_gold/txt/
GOLD_ANN_DIR=data/processed/eval_gold/ann/
# run once per SPAN_MATCH_MODE: exact, then overlap
```
Requires `java` (present) and `maven` (to build brateval, not yet installed).

## Fairness notes
- Both systems align their *own* extracted text to the *same* gold — text
  differences (fitz vs BioBERTa) are absorbed by the normalized alignment.
- Check `alignment_report.csv` for low `match_ratio` / high
  `dropped_boundary_straddle` before trusting a document's score.
- Hyperparameters (our k / prompt; their training) tuned only on a **trainset**
  split — never the testset.
