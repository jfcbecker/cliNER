"""Entity extractors for the clean-criteria NER eval.

An extractor maps a criterion string (+ optional retrieved exemplars) to a list
of (text, entity_type) predictions.

- `DictionaryExtractor`: no-GPU gazetteer baseline (trainset entity strings found
  as substrings). Runs now; establishes a floor and validates the harness.
- `LLMExtractor`: the real few-shot extractor (frozen Qwen). Prompt builder is
  ready; the model call is the GPU seam and raises until wired to vLLM/transformers.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def _norm(t: str) -> str:
    return " ".join(t.split()).lower()


class DictionaryExtractor:
    """Gazetteer tagger: predict any trainset entity string that appears in the
    criterion, typed by its most frequent trainset type. Greedy longest-match so
    a longer entity isn't shadowed by a shorter substring of it."""

    def __init__(self, pool_path: Path, min_count: int = 1):
        type_counts: dict[str, Counter[str]] = defaultdict(Counter)
        with open(pool_path, encoding="utf-8") as fh:
            for line in fh:
                for e in json.loads(line)["entities"]:
                    type_counts[_norm(e["text"])][e["entity_type"]] += 1
        self.gaz = {
            term: c.most_common(1)[0][0]
            for term, c in type_counts.items()
            if term and sum(c.values()) >= min_count
        }
        # longest terms first for greedy non-overlapping matching
        self.terms = sorted(self.gaz, key=len, reverse=True)

    def extract(self, criterion: str, exemplars=None) -> list[tuple[str, str]]:
        low = _norm(criterion)
        taken = [False] * len(low)
        preds: list[tuple[str, str]] = []
        for term in self.terms:
            start = low.find(term)
            while start != -1:
                end = start + len(term)
                # word-ish boundary + not already covered by a longer term
                if not any(taken[start:end]):
                    left_ok = start == 0 or not low[start - 1].isalnum()
                    right_ok = end == len(low) or not low[end].isalnum()
                    if left_ok and right_ok:
                        preds.append((term, self.gaz[term]))
                        for i in range(start, end):
                            taken[i] = True
                start = low.find(term, start + 1)
        return preds


def build_prompt(criterion: str, exemplars: list[dict], entity_types: list[str]) -> str:
    """Few-shot NER prompt: retrieved criteria as worked examples, then the query."""
    lines = [
        "Extract clinical eligibility entities from the criterion.",
        f"Entity types: {', '.join(entity_types)}.",
        'Return JSON: [{"text": ..., "entity_type": ...}].',
        "",
    ]
    for ex in exemplars:
        ents = json.dumps([{"text": e["text"], "entity_type": e["entity_type"]} for e in ex["entities"]],
                          ensure_ascii=False)
        lines += [f"Criterion: {ex['text']}", f"Entities: {ents}", ""]
    lines += [f"Criterion: {criterion}", "Entities:"]
    return "\n".join(lines)


class LLMExtractor:
    """Frozen-Qwen few-shot extractor. GPU seam: `generate` must be wired to a
    served model (vLLM / transformers) with constrained JSON decoding."""

    def __init__(self, entity_types: list[str], generate=None):
        self.entity_types = entity_types
        self.generate = generate  # callable(prompt:str) -> str (model output)

    def extract(self, criterion: str, exemplars: list[dict]) -> list[tuple[str, str]]:
        if self.generate is None:
            raise NotImplementedError(
                "LLMExtractor needs a `generate` callable (Qwen on GPU). Prompt is "
                "ready via build_prompt(); wire vLLM/transformers to run this."
            )
        prompt = build_prompt(criterion, exemplars, self.entity_types)
        raw = self.generate(prompt)
        try:
            items = json.loads(re.search(r"\[.*\]", raw, re.S).group())
            return [(it["text"], it["entity_type"]) for it in items]
        except Exception:
            return []
