"""`generate` adapter for a vLLM OpenAI-compatible server (Qwen3, non-thinking).

Returns a `generate(prompt) -> str` callable that plugs straight into
`cliner.eval.extractors.LLMExtractor`. Output is constrained to the entity-list
JSON schema via vLLM guided decoding, so parsing is trivial and reliable.

Start the server in your Lightning Studio (see cliner/serve/README.md):

    vllm serve Qwen/Qwen3-8B --port 8000

then build a callable:

    from cliner.serve.vllm_client import make_generate
    generate = make_generate()            # -> hits http://localhost:8000/v1
"""

from __future__ import annotations

from cliner.chia.entity_types import CANONICAL_ENTITY_TYPES

# JSON schema the model output is constrained to (vLLM `guided_json`).
ENTITY_LIST_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "entity_type": {"type": "string", "enum": sorted(CANONICAL_ENTITY_TYPES)},
        },
        "required": ["text", "entity_type"],
        "additionalProperties": False,
    },
}

DEFAULT_ENDPOINT = "http://localhost:8000/v1"
DEFAULT_MODEL = "Qwen/Qwen3-8B"


def make_generate(
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    guided_json: dict | None = ENTITY_LIST_SCHEMA,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    enable_thinking: bool = False,
):
    """Build a `generate(prompt)->str` calling the vLLM OpenAI chat endpoint.

    - `guided_json` forces schema-valid output (constrained decoding). Defaults to
      the entity-list schema (extraction); pass a different schema for other tasks
      (e.g. the string-array schema for step-4 segmentation), or None for freeform.
    - `chat_template_kwargs={"enable_thinking": False}` puts Qwen3 in non-thinking
      mode (no chain-of-thought preamble) — wasted overhead for tagging.
    """
    from openai import OpenAI  # lazy: only needed where the model is served

    client = OpenAI(base_url=endpoint, api_key="EMPTY")

    def generate(prompt: str) -> str:
        extra_body: dict = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
        if guided_json is not None:
            extra_body["guided_json"] = guided_json
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
        )
        return resp.choices[0].message.content or "[]"

    return generate
