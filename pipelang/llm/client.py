"""Gemini (Vertex AI) wrapper with disk caching and token logging.

Every call is cached on disk, keyed by sha256(prompt + model + schema +
temperature), so re-running the benchmark costs $0 and gives identical
results. Every call also appends a line to logs/tokens.jsonl.

Setup (one time):
    pip install google-genai
    gcloud auth application-default login
    # or, without GCP billing: export GEMINI_API_KEY=<key from aistudio.google.com>
    export GOOGLE_CLOUD_PROJECT=your-project-id
    export GOOGLE_CLOUD_LOCATION=global          # gemini-3.5-flash is served from global/us/eu
    export GEMINI_MODEL=gemini-3.5-flash
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / ".llm_cache"
LOG_FILE = ROOT / "logs" / "tokens.jsonl"

# Check the Vertex AI model list and set GEMINI_MODEL to the current Flash model.
def _env(name: str) -> Optional[str]:
    """Read an env var, treating empty values and unexpanded "$VAR" placeholders as unset.
    MCP clients can pass either one when a referenced variable isn't defined."""
    v = os.environ.get(name, "").strip()
    return None if not v or v.startswith("$") else v


# gemini-2.5-flash was retired on Vertex AI (Oct 2026). gemini-3.5-flash is served from the
# `global` location (and the `us` / `eu` multi-regions), not us-central1.
DEFAULT_MODEL = _env("GEMINI_MODEL") or "gemini-3.5-flash"
DEFAULT_LOCATION = "global"
DEFAULT_TEMPERATURE = 0.1


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    output_tokens: int
    cached: bool
    model: str


def _cache_key(prompt: str, model: str, schema: Optional[dict], temperature: float, system: Optional[str]) -> str:
    blob = json.dumps(
        {"prompt": prompt, "model": model, "schema": schema, "temperature": temperature, "system": system},
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def _log(entry: dict) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a") as f:
        f.write(json.dumps(entry) + "\n")


_client = None


def _get_client():
    global _client
    if _client is None:
        from google import genai  # imported lazily so the parser works without it

        # Fallback: a Gemini API key from aistudio.google.com (no GCP billing needed).
        api_key = _env("GEMINI_API_KEY")
        if api_key and not _env("GOOGLE_CLOUD_PROJECT"):
            _client = genai.Client(api_key=api_key)
            return _client
        if not _env("GOOGLE_CLOUD_PROJECT"):
            raise ValueError("GOOGLE_CLOUD_PROJECT is not set. Run `gcloud auth application-default login` "
                             "and `export GOOGLE_CLOUD_PROJECT=<your-project-id>` (see README).")
        _client = genai.Client(
            vertexai=True,
            project=_env("GOOGLE_CLOUD_PROJECT"),
            location=_env("GOOGLE_CLOUD_LOCATION") or DEFAULT_LOCATION,
        )
    return _client


def generate(
    prompt: str,
    *,
    system: Optional[str] = None,
    response_schema: Optional[dict] = None,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    tag: str = "",
) -> LLMResult:
    """Call Gemini. If response_schema (a JSON Schema dict) is given, the
    output is constrained to JSON matching it (Condition b)."""
    key = _cache_key(prompt, model, response_schema, temperature, system)
    path = CACHE_DIR / f"{key}.json"

    if path.exists():
        data = json.loads(path.read_text())
        _log({"ts": time.time(), "tag": tag, "model": model, "cached": True,
              "prompt_tokens": data["prompt_tokens"], "output_tokens": data["output_tokens"]})
        return LLMResult(**data, cached=True)

    from google.genai import types

    config = types.GenerateContentConfig(temperature=temperature, system_instruction=system)
    if response_schema is not None:
        config.response_mime_type = "application/json"
        config.response_json_schema = response_schema

    resp = None
    for attempt in range(6):      # back off on rate limits / overload (429, 500, 503)
        try:
            resp = _get_client().models.generate_content(model=model, contents=prompt, config=config)
            break
        except Exception as e:
            code = getattr(e, "code", None)
            if code not in (429, 500, 503) or attempt == 5:
                raise
            time.sleep(min(60, 4 * 2 ** attempt))
    usage = resp.usage_metadata
    data = {
        "text": resp.text or "",
        "prompt_tokens": usage.prompt_token_count or 0,
        "output_tokens": usage.candidates_token_count or 0,
        "model": model,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    _log({"ts": time.time(), "tag": tag, "model": model, "cached": False,
          "prompt_tokens": data["prompt_tokens"], "output_tokens": data["output_tokens"]})
    return LLMResult(**data, cached=False)


if __name__ == "__main__":
    # Smoke test:  python -m pipelang.llm.client
    r = generate("Reply with exactly: hello pipelang", tag="smoke")
    print(r)
    r2 = generate("Reply with exactly: hello pipelang", tag="smoke")
    print("second call cached:", r2.cached)
