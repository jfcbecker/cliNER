# Clinical trial eligibility criteria extraction POC

## Goal

10-day proof-of-concept pipeline that extracts Chia-style entities from clinical
trial protocol PDFs. Input: a full protocol document (e.g. `NCT00183885_Prot_SAP_000.pdf`,
~40 pages). Output: structured, typed entities per inclusion/exclusion criterion.

Two things the POC must demonstrate:
1. **Accuracy** — entity-level F1 against a held-out Chia test set.
2. **Pipeline demo** — the same engine running end-to-end on real, unseen protocol PDFs.

Explicitly out of scope for this POC:
- Chia's relations / DAG / boolean logic layer (dropped — flat entities only)
- CDISC CT normalization and OMOP CDM mapping (only relevant if a later phase needs them)
- USDM conformance (deferred to a later roadmap phase)

## Data source: Chia corpus

Kury et al., "Chia, a large annotated corpus of clinical trial eligibility criteria,"
*Scientific Data* 7, 281 (2020). https://doi.org/10.1038/s41597-020-00620-0

- 1,000 interventional, phase 4 trials sampled from ClinicalTrials.gov (Aug 2018 pull)
- 12,409 annotated eligibility criteria, 41,487 distinctive entities (15 entity types),
  25,017 relationships (12 types) — we use entities only, not relationships
- Annotated by two medically-trained annotators in brat, following the Chia Annotation
  Model (CAM); entity categories align with OMOP CDM domains
- Non-flat: supports discontinuous/overlapping/nested entities (e.g. coordination
  ellipsis — "pulmonary, hepatic or hematological cancer"). **Open decision:** collapse
  to non-overlapping spans for the flat schema, or preserve. Leaning toward collapsing
  for POC simplicity.

**Data files:** https://doi.org/10.6084/m9.figshare.11855817 — two folders, *With Scope*
and *Without Scope* (Scope = nested-logic construct, not needed since relations are
dropped — use **Without Scope**). Format: `.txt` (raw criterion text) + `.ann` (brat
format: entity type, span, text) per trial, per inclusion/exclusion status.

**Processing code:** https://github.com/WengLab-InformaticsResearch/CHIA (`chia.R`)

**Split strategy:** split by *trial*, not by individual criterion, into an exemplar
pool (few-shot retrieval source) and a held-out test set (Track A eval only, never
shown to the model). Splitting at the criterion level risks vocabulary/topic leakage
between pools since criteria from the same trial are often related.

**Building one exemplar entry (concrete recipe).** Each trial gives two `.txt`
files (`<NCT_ID>_inc.txt`, `<NCT_ID>_exc.txt`) plus matching `.ann` files. Example
from `NCT01639664_inc.txt` / `NCT01639664_exc.txt`:

```
NCT01639664_inc.txt:
All patients admitted to the ICU in septic shock
All patients that develop septic shock while in the ICU

NCT01639664_exc.txt:
Age less than 14 years
Pregnancy
Estimated life expectancy (due to comorbidities) less than 90 days
...
```

Each **line** is one criterion, not the whole file — do not concatenate a file
into a single string. Per line, build one exemplar record:

```python
{
    "text": "Age less than 14 years",          # the line, stripped
    "entities": [...],                          # from the matching .ann file,
                                                  # filtered to this line's offsets
    "inclusion": False,                          # from filename: _inc -> True, _exc -> False
    "trial_id": "NCT01639664",
}
```

The `_inc` / `_exc` filename suffix sets `inclusion` directly. The `entities`
list requires the matching `.ann` file — the `.txt` alone only gives criterion
text, not tags. If a trial's `.ann` file isn't available, that trial's lines
can't be used as an exemplar (no annotation to demonstrate) or as a Track A
test item (nothing to score against).

## Entity schema (flat, no relations)

```python
class Entity(BaseModel):
    text: str
    entity_type: str  # Condition, Drug, Procedure, Measurement, Value, Temporal,
                       # Negation, Qualifier, Person, Observation, Device, Visit, ...
    start: int | None = None
    end: int | None = None

class Criterion(BaseModel):
    raw_text: str
    inclusion: bool
    entities: list[Entity]
```

## Pipeline architecture

Input is a full protocol PDF, not a pre-segmented criterion sentence — this is the
key thing that makes the design different from naive single-sentence NER.

```
1. Extract text        PDF -> paged text, page numbers preserved
2. Localize section     TF-IDF ranking of pages against eligibility-criteria
                         vocabulary + heading match as confidence booster.
                         Ambiguous/no match -> flag for human review, don't guess.
3. Detect boundary       find where the next numbered section begins ->
                         narrowed section text (~1-2 pages)
4. Segment criteria (LLM)   section text -> list[str], one per criterion,
                         preserving original numbering. LLM-based (not rule-based —
                         real protocols have nested sub-items like "a/b/c" lettered
                         alternatives and trailing qualifier sentences that regex
                         segmentation mishandles).
5. Retrieve exemplars    per segmented criterion: embed with sentence-transformers,
                         cosine similarity against the offline-built Chia exemplar
                         index, return top-k (k=3-5, likely smaller for local LLM
                         context limits — not yet finalized)
6. Extract entities (LLM)   criterion + retrieved exemplars -> Criterion object,
                         constrained decoding to the Pydantic schema
7. Validate output       does raw_text trace back to source? flag cross-references
                         (e.g. "(5.1.9)") or lettered sub-items (a/b/c) as known
                         partial-coverage cases rather than passing silently
8. Output                validated Criterion objects -> structured JSON
```

**Offline, one-time (not part of per-document run):** embed the full Chia exemplar
pool once, store `(embedding, annotated_criterion)` pairs. Step 5 queries this
static index — never re-embed the exemplar pool per document.

**Review queue:** steps 2, 4, and 7 can each flag to a human-review queue
(ambiguous section match, unverifiable segmentation, failed validation /
compound-criterion detected) rather than silently proceeding on a guess.

**Segmentation and extraction are two separate LLM calls, not one joint call.**
Rationale: separable failure modes (bad split vs. bad tagging are distinguishable
and independently debuggable), and per-criterion retrieval (step 5) needs discrete
segmented criteria to operate on — a single joint call would force retrieval to
work against the whole undifferentiated section, diluting exemplar relevance
toward whatever topic dominates the section by word count.

## Model

**Local LLM**, not Claude — used for both the segmentation call (step 4) and the
extraction call (step 6). Same model for both; no reason to use different models
for two structured-generation tasks that differ only in output schema.

**Current recommendation: Qwen3-8B, non-thinking mode.**
- Outperforms Qwen2.5-14B on many benchmarks despite being smaller — Qwen3 is a
  generation ahead of Qwen2.5, not just a size variant.
- Runs on modest local hardware (~8-12GB VRAM), fits a typical local POC setup.
- Native 32K context — comfortably covers narrowed section + retrieved exemplars.
- Apache 2.0; mature vLLM/Ollama support for structured-output/constrained decoding.
- **Use non-thinking mode explicitly** — Qwen3's thinking mode emits chain-of-thought
  traces before answering, which is wasted overhead for a tagging/extraction task
  with no reasoning benefit here.
- If more GPU headroom is available: Qwen3-14B, same family/tooling, better on
  harder compound criteria (e.g. the 5.1.1/5.2.2-style cases noted below).
- Caveat: this is a prediction from general benchmark performance and tooling
  maturity, not a study run on Chia-style eligibility-criteria extraction
  specifically — confirm empirically via Track A before committing (e.g. run
  Qwen3-8B against Qwen3-14B, or a non-Qwen comparison point like Llama 3.3-8B,
  on the same held-out set).

*Superseded candidates* (considered earlier, before checking current model
landscape — Qwen2.5 is no longer the efficient choice it was once Qwen3 released):
Llama 3.1/3.2 8B, Qwen2.5 7B/14B, Mistral 7B, BioMistral-7B, Meditron-7B. On the
general-vs-biomedical-tuned question specifically: a recent comparison of smaller
open-weight models on biomedical QA found general models (Phi-4, Gemma-3-12B)
holding up reasonably against biomedical-tuned variants at the same size —
consistent with leaning general + strong instruction-following over
domain-pretrained for an extraction (not clinical-reasoning) task.

**Constrained/guided decoding is required**, not optional — small local models are
less reliable than Claude at freeform schema adherence, especially for
segmentation's variable-length list output. Use `outlines`, `guidance`, or vLLM's
structured-output mode rather than relying on prompt instructions alone.

## Retrieval design

**What gets embedded vs. what gets carried along.** Only `raw_text` is embedded —
entities are never encoded into the vector, they ride along as metadata attached
to it:

```python
vector = embedder.encode(exemplar["text"])       # text only, in
exemplar_index.append((vector, exemplar))         # full record (text+entities+
                                                    # inclusion+trial_id), out
```

At query time, the new criterion is embedded the same way, compared by cosine
similarity against stored vectors, and the top-k closest *full records*
(entities included) are returned — similarity is decided by text alone, but the
retrieval result carries the entities with it.

**Where this connects to step 6 — "few-shot demonstration" explained.** The
records retrieved in step 5 are injected into the extraction prompt in step 6 as
worked examples: "here's a similar criterion, and here's how it was correctly
tagged" — then the model is asked to tag the new criterion the same way. That's
what "few-shot" means here: no fine-tuning, just relevant labeled examples shown
in-context at inference time. The entities matter in two separate places for two
separate reasons — as the few-shot demonstration content in step 6, and
separately, as the gold labels Track A scores predictions against on the
held-out test set.

- Retriever: SBERT (`all-mpnet-base-v2` or similar) or TF-IDF — per Ge et al. 2025
  (RAG-based dynamic prompting for biomedical NER), these two retrievers
  outperformed denser options like ColBERT/DPR on biomedical NER tasks; denser
  embeddings can overfit to semantically-related-but-contextually-irrelevant matches.
- Dynamic per-criterion retrieval (top-k similar Chia exemplars), not a static
  fixed few-shot set — dynamic retrieval consistently outperformed static
  prompting in the cited paper.
- Caution from the same paper: more shots isn't always better — diminishing
  returns and token-budget dilution are real; don't default to a large k without
  testing.
- Note: Ge et al. tested five biomedical NER datasets (Reddit-Impacts, BC5CDR,
  MIMIC-III, NCBI-Disease, Med-Mentions) — not Chia, not eligibility criteria
  specifically. The retrieval-method findings transfer by analogy, not by direct
  replication. No published study currently combines Chia + retrieval-augmented
  few-shot NER specifically — this POC is a novel (low-risk) extension, not a
  reproduction.

## Evaluation — two tracks

**Track A — accuracy.** Run extraction on the Chia held-out test set (same trial-level
split as the exemplar pool). Score entity-level strict/relaxed F1 against gold
annotations. Ablation: retrieved exemplars vs. random exemplars, to isolate the
specific benefit of retrieval (expect ~5-7% F1 improvement based on the cited
literature, though on a different dataset).

**Track B — pipeline demo.** Run the full 8-stage pipeline (localization through
extraction) on real, unseen protocol PDFs — e.g. ClinicalTrials.gov downloads. No
gold labels here; validated by manual spot-check. Purpose is showing the pipeline
generalizes to messy real-world input, not producing a metric.

**Known limitation on transfer between tracks:** Track A evaluates on clean,
pre-segmented Chia sentences; Track B evaluates on criteria produced by our own
segmenter from real documents, which may be structurally messier (see example
below). Track A's F1 number doesn't necessarily predict Track B performance —
treat them as separate distributions, not two views of the same capability.

## Known limitations (accepted for POC scope)

- **Dropping Chia's relations loses real information on real protocols.** Example
  from `NCT00183885_Prot_SAP_000.pdf` (criterion 5.2.2): an exclusion criterion
  containing a parenthetical cross-reference to a different criterion number
  (5.1.9) that partially overrides the exclusion. Flat entity extraction cannot
  represent this; validate step flags it rather than silently mangling it.
- **Nested/lettered sub-criteria** (e.g. criterion 5.1.1 in the same document: a
  3-way OR of diagnostic methods, a/b/c, plus a trailing qualifier sentence)
  are a known segmentation challenge — motivated the LLM-based (not rule-based)
  segmentation approach in step 4.
- **Coordination ellipsis / overlapping spans** in Chia's native annotation —
  decision on whether to collapse or preserve not yet finalized (see Data source
  section above).

## Open questions

- [ ] Confirm Qwen3-8B (non-thinking) empirically via Track A before committing;
      serving stack still open (Ollama vs. vLLM vs. plain transformers)
- [ ] Overlapping/discontinuous span handling (collapse vs. preserve)
- [ ] Exact k for few-shot retrieval with local model context limits
- [ ] Whether TF-IDF or SBERT performs better for section localization on a
      broader sample of real protocols beyond the one test document so far
