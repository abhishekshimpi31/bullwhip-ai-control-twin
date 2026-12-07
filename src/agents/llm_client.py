"""Shared Google AI Studio (Gemini) API client with graceful offline/rate-limit fallback.

Reads ``GEMINI_API_KEY`` and optional ``GEMINI_MODEL`` from the root ``.env`` file.
All agent modules call ``call_gemini_text`` or ``call_gemini_json`` so API handling,
JSON extraction, and error fallbacks live in one DRY place.
"""

import json
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

import config
from src.logger import get_logger


logger = get_logger("llm_client")

load_dotenv(PROJECT_ROOT / ".env", override=False)


def get_api_key() -> str:
    """Return GEMINI_API_KEY from environment (.env), or empty string if unset."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_model_name() -> str:
    """Return configured Gemini model name from .env or config default."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return os.getenv("GEMINI_MODEL", config.DEFAULT_GEMINI_MODEL).strip() or config.DEFAULT_GEMINI_MODEL


def is_llm_available() -> bool:
    """Check whether a non-empty GEMINI_API_KEY is configured."""
    return bool(get_api_key())


def _extract_json_block(raw_text: str) -> dict | None:
    """Parse JSON from a raw Gemini response (handles fenced ```json blocks cleanly)."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Failed to parse JSON from Gemini response: %s", raw_text[:200])
        return None


def _call_with_model_fallback(
    client,
    model_name: str,
    contents: str,
    gen_config,
):
    """Try primary model and cleanly fall back across GEMINI_FALLBACK_MODELS on 404/429/503."""
    fallback_models = getattr(config, "GEMINI_FALLBACK_MODELS", ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"])
    candidates = [model_name] + [m for m in fallback_models if m != model_name]
    last_exc = None
    for idx, candidate in enumerate(candidates):
        try:
            resp = client.models.generate_content(
                model=candidate,
                contents=contents,
                config=gen_config,
            )
            return resp, candidate
        except Exception as exc:
            last_exc = exc
            if idx < len(candidates) - 1:
                logger.warning(
                    "Model '%s' unavailable (%s); trying fallback '%s'.",
                    candidate,
                    str(exc)[:90],
                    candidates[idx + 1],
                )
    raise last_exc


def call_gemini_text(
    system_prompt: str,
    user_prompt: str,
    temperature: float = config.GEMINI_TEMPERATURE,
    model_override: str | None = None,
) -> str | None:
    """Call Google AI Studio Gemini model and return text, or None on missing key/error."""
    api_key = get_api_key()
    if not api_key:
        logger.info("GEMINI_API_KEY not set in .env; using deterministic fallback.")
        return None

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=getattr(config, "GEMINI_TIMEOUT_MS", 15000)),
        )
        model_name = model_override or get_model_name()
        gen_config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
        )
        response, used_model = _call_with_model_fallback(client, model_name, user_prompt, gen_config)
        text = (response.text or "").strip()
        logger.info("Gemini call succeeded (model=%s, chars=%d)", used_model, len(text))
        return text if text else None
    except Exception as exc:
        logger.warning("Gemini API call failed (%s); falling back gracefully.", exc)
        return None


def call_gemini_json(
    system_prompt: str,
    user_prompt: str,
    temperature: float = config.GEMINI_TEMPERATURE,
    model_override: str | None = None,
) -> dict | None:
    """Call Gemini requesting structured JSON output and parse into a Python dict."""
    api_key = get_api_key()
    if not api_key:
        logger.info("GEMINI_API_KEY not set in .env; using deterministic fallback.")
        return None

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=getattr(config, "GEMINI_TIMEOUT_MS", 15000)),
        )
        model_name = model_override or get_model_name()
        gen_config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            response_mime_type="application/json",
        )
        response, used_model = _call_with_model_fallback(client, model_name, user_prompt, gen_config)
        raw_text = (response.text or "").strip()
        parsed = _extract_json_block(raw_text)
        if parsed is not None:
            logger.info("Gemini JSON call succeeded (model=%s)", used_model)
        return parsed
    except Exception as exc:
        logger.warning("Gemini JSON API call failed (%s); falling back gracefully.", exc)
        return None
