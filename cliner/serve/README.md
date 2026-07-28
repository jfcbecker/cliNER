# Serving Qwen3 on Lightning AI (the extraction LLM)

The extraction/segmentation LLM is the only GPU-dependent piece. Run it in a
**Lightning AI Studio** with a GPU attached; everything else already runs on CPU.

## 1. Studio + GPU
- **L4 / A10G (24 GB)** — runs Qwen3-8B in **bf16** (~16 GB) with room for context.
  Cleanest for the fair comparison (matches a fine-tuned fp16 8B).
- **T4 (16 GB)** — fp16 8B does **NOT** fit (weights alone ~16.4 GB) and Turing has
  no bf16, so you **must run 4-bit quantized** (AWQ). ~5.5 GB weights, fits fine.
  Note the quantization when comparing against a fine-tuned fp16 model.

## 2. Bring the repo + prebuilt artifacts
Upload/clone `cliNER` including `data/processed/`:
- `exemplar_index/` — the retrieval index (embeddings + pool)
- `chia_exemplar_pool.jsonl`, `testset_gold_criteria.jsonl`, `eval_gold/`

(Or rebuild the index in the Studio: `python -m cliner.embed.index build`.)

## 3. Install
```bash
pip install vllm openai sentence-transformers
```

## 4. Serve Qwen3-8B (terminal 1)
```bash
# L4 / A10G (24 GB) — bf16
vllm serve Qwen/Qwen3-8B --port 8000 --gpu-memory-utilization 0.90

# T4 (16 GB) — MUST be 4-bit (fp16 8B won't fit); verify the AWQ repo id on HF
vllm serve Qwen/Qwen3-8B-AWQ --quantization awq --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.90
# no AWQ repo? on-the-fly 4-bit on the base model:
# vllm serve Qwen/Qwen3-8B --quantization bitsandbytes --dtype float16 --max-model-len 4096 --gpu-memory-utilization 0.90
```

Prereq (Lightning single conda env): `pip install -U "pandas>=2.2.3"` — the base
image ships pandas built for numpy 1.x, which breaks vLLM's import under numpy 2.
Non-thinking mode and JSON-constrained output are set **per request** by the
adapter (`chat_template_kwargs={"enable_thinking": false}` + `guided_json`), so no
special serve flags are needed.

## 5. Run the evals (terminal 2)

The client needs **only `openai`** if you use the **precomputed-retrieval** gold
(`testset_gold_criteria.retrieved.jsonl`, generated offline via
`python -m cliner.eval.precompute_retrieval`). No sentence-transformers / torch /
numpy on the client — sidesteps the Studio dependency mess.

```bash
pip install openai
python -m cliner.eval.ner_eval --extractor llm \
    --gold data/processed/testset_gold_criteria.retrieved.jsonl \
    --endpoint http://localhost:8000/v1 --model <the-model-vllm-is-serving> -k 5 --limit 20
# drop --limit for the full 669-criterion run
```
`--model` must match what vLLM loaded (e.g. `Qwen/Qwen3-8B` or `Qwen/Qwen3-8B-AWQ`).
Without the `.retrieved.jsonl` gold, the client falls back to loading the SBERT
index (needs sentence-transformers) — avoid that on Lightning.

**End-to-end eval** (Track B): needs the system `.ann` emitter (offset
propagation through the pipeline) — still to build — then the colleague's
`remap_offsets.py` + brateval.

## Notes
- `make_generate()` in `vllm_client.py` is the seam. It's also usable directly
  from Python for the segmentation call (step 4) later.
- Prefer bf16 (no quantization) if the GPU fits — best extraction quality, which
  is what Track A / the NER eval measures.
- Fallback without vLLM: `transformers` + `outlines` for guided decoding, or a
  plain `transformers` generate wrapped as `generate(prompt)->str` (lose vLLM's
  throughput + native `guided_json`).
```
