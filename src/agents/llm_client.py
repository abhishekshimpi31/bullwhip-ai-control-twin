"""Unified Multi-Provider LLM Client with LangSmith Observability & Output Guardrails.

- Primary Provider: OpenAI (wrapped with ``langsmith.wrappers.wrap_openai``)
- Backup Provider: Google AI Studio Gemini (traced with ``@traceable(run_type="llm")``)
- Observability: Reads ``LANGSMITH_TRACING``, ``LANGSMITH_API_KEY``, ``LANGSMITH_PROJECT``,
  and ``LANGSMITH_AGENT_ID`` from root ``.env``; degrades cleanly to no-op if unset.
"""

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

import config
from src.agents.guardrails import sanitize_llm_output
from src.logger import get_logger


logger = get_logger("llm_client")

load_dotenv(PROJECT_ROOT / ".env", override=False)


_CACHED_AGENT_ID = "bullwhip-ai-control-twin"


def _sync_langsmith_env() -> bool:
    """Configure LangSmith cleanly without LANGSMITH_PROJECT vs LANGSMITH_AGENT_ID conflict."""
    global _CACHED_AGENT_ID
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    agent_id = os.getenv("LANGSMITH_AGENT_ID", "").strip()
    if agent_id:
        _CACHED_AGENT_ID = agent_id
        if not os.getenv("LANGSMITH_PROJECT"):
            os.environ["LANGSMITH_PROJECT"] = agent_id
        # LangSmith 0.16 forbids setting both LANGSMITH_PROJECT and LANGSMITH_AGENT_ID simultaneously
        os.environ.pop("LANGSMITH_AGENT_ID", None)
        os.environ.pop("LANGSMITH_AGENT_ENVIRONMENT", None)
    tracing_on = os.getenv("LANGSMITH_TRACING", "").lower() in {"true", "1", "yes"}
    has_key = bool(os.getenv("LANGSMITH_API_KEY", "").strip())
    return tracing_on and has_key


def get_langsmith_status() -> dict[str, Any]:
    """Return active LangSmith observability status and project/agent ID."""
    enabled = _sync_langsmith_env()
    return {
        "enabled": enabled,
        "project": os.getenv("LANGSMITH_PROJECT", _CACHED_AGENT_ID),
        "agent_id": _CACHED_AGENT_ID,
    }


def traceable_op(name: str, run_type: str = "chain") -> Callable:
    """Safe @traceable decorator attaching agent_id metadata & project_name."""
    _sync_langsmith_env()
    project_name = os.getenv("LANGSMITH_PROJECT", _CACHED_AGENT_ID)
    try:
        from langsmith import traceable

        return traceable(
            name=name,
            run_type=run_type,
            project_name=project_name,
            tags=[_CACHED_AGENT_ID],
            metadata={"agent_id": _CACHED_AGENT_ID},
        )
    except Exception:
        def _noop(fn):
            return fn
        return _noop


def get_openai_api_key() -> str:
    """Return OPENAI_API_KEY from environment (.env), or empty string."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return os.getenv("OPENAI_API_KEY", "").strip()


def get_api_key() -> str:
    """Return GEMINI_API_KEY from environment (.env), or empty string."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_provider_status() -> dict[str, bool]:
    """Report which API providers & observability services are active."""
    return {
        "openai": bool(get_openai_api_key()),
        "gemini": bool(get_api_key()),
        "langsmith": _sync_langsmith_env(),
    }


def is_llm_available() -> bool:
    """Check whether either OpenAI or Gemini API key is configured."""
    status = get_provider_status()
    return status["openai"] or status["gemini"]


def get_model_name() -> str:
    """Return default primary model (OpenAI if key set, else Gemini)."""
    if get_openai_api_key():
        return getattr(config, "DEFAULT_LLM_MODEL", "gpt-4.1")
    return getattr(config, "DEFAULT_GEMINI_MODEL", "gemini-3.5-flash")


def _extract_json_block(raw_text: str) -> dict | None:
    """Parse JSON from a raw model response (handles fenced ```json blocks cleanly)."""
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
        logger.warning("Failed to parse JSON from LLM response: %s", raw_text[:200])
        return None


def _call_openai(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    json_mode: bool,
) -> str | None:
    """Call OpenAI Chat Completions API wrapped with LangSmith tracing."""
    api_key = get_openai_api_key()
    if not api_key:
        return None

    try:
        from openai import OpenAI

        timeout_sec = float(getattr(config, "LLM_TIMEOUT_SEC", 20.0))
        client = OpenAI(api_key=api_key, timeout=timeout_sec)
        if _sync_langsmith_env():
            try:
                from langsmith.wrappers import wrap_openai

                client = wrap_openai(client)
            except Exception as exc:
                logger.warning("LangSmith wrap_openai skipped (%s).", str(exc)[:80])

        kwargs: dict = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = client.chat.completions.create(**kwargs)
        text = sanitize_llm_output((resp.choices[0].message.content or "").strip())
        logger.info("OpenAI call succeeded (model=%s, json=%s, chars=%d)", model_name, json_mode, len(text or ""))
        return text if text else None
    except Exception as exc:
        logger.warning("OpenAI call failed for '%s' (%s).", model_name, str(exc)[:140])
        return None


@traceable_op(name="gemini_generate_content", run_type="llm")
def _call_gemini(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    json_mode: bool,
) -> str | None:
    """Call Google AI Studio Gemini API with fallback chain & LangSmith tracing."""
    api_key = get_api_key()
    if not api_key:
        return None

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=getattr(config, "GEMINI_TIMEOUT_MS", 15000)),
        )
        fallback_models = getattr(config, "GEMINI_FALLBACK_MODELS", ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"])
        candidates = [model_name] + [m for m in fallback_models if m != model_name]

        gen_kwargs = {
            "system_instruction": system_prompt,
            "temperature": temperature,
        }
        if json_mode:
            gen_kwargs["response_mime_type"] = "application/json"
        gen_config = types.GenerateContentConfig(**gen_kwargs)

        for idx, cand in enumerate(candidates):
            try:
                resp = client.models.generate_content(model=cand, contents=user_prompt, config=gen_config)
                text = sanitize_llm_output((resp.text or "").strip())
                logger.info("Gemini call succeeded (model=%s, json=%s, chars=%d)", cand, json_mode, len(text or ""))
                return text if text else None
            except Exception as exc:
                if idx < len(candidates) - 1:
                    logger.warning("Gemini '%s' unavailable (%s); trying '%s'.", cand, str(exc)[:90], candidates[idx + 1])
                else:
                    logger.warning("Gemini fallback exhausted (%s).", str(exc)[:120])
        return None
    except Exception as exc:
        logger.warning("Gemini client error (%s).", str(exc)[:120])
        return None


@traceable_op(name="call_llm_text", run_type="chain")
def call_llm_text(
    system_prompt: str,
    user_prompt: str,
    temperature: float = config.GEMINI_TEMPERATURE,
    model_override: str | None = None,
) -> tuple[str | None, str]:
    """Call selected LLM (OpenAI or Gemini) for text, with cross-provider fallback."""
    chosen = (model_override or get_model_name()).strip()
    if chosen == "offline":
        return None, "offline"

    if chosen.startswith("gpt-"):
        text = _call_openai(chosen, system_prompt, user_prompt, temperature, json_mode=False)
        if text:
            return text, chosen
        if chosen != "gpt-4.1-mini":
            text = _call_openai("gpt-4.1-mini", system_prompt, user_prompt, temperature, json_mode=False)
            if text:
                return text, "gpt-4.1-mini"
        gem_default = getattr(config, "DEFAULT_GEMINI_MODEL", "gemini-3.5-flash")
        text = _call_gemini(gem_default, system_prompt, user_prompt, temperature, json_mode=False)
        return (text, gem_default) if text else (None, "offline")

    text = _call_gemini(chosen, system_prompt, user_prompt, temperature, json_mode=False)
    if text:
        return text, chosen
    text = _call_openai("gpt-4.1-mini", system_prompt, user_prompt, temperature, json_mode=False)
    return (text, "gpt-4.1-mini") if text else (None, "offline")


@traceable_op(name="call_llm_json", run_type="chain")
def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    model_override: str | None = None,
) -> tuple[dict | None, str]:
    """Call selected LLM (OpenAI or Gemini) for strict JSON, with cross-provider fallback."""
    chosen = (model_override or get_model_name()).strip()
    if chosen == "offline":
        return None, "offline"

    if chosen.startswith("gpt-"):
        raw = _call_openai(chosen, system_prompt, user_prompt, temperature, json_mode=True)
        parsed = _extract_json_block(raw) if raw else None
        if parsed is not None:
            return parsed, chosen
        if chosen != "gpt-4.1-mini":
            raw = _call_openai("gpt-4.1-mini", system_prompt, user_prompt, temperature, json_mode=True)
            parsed = _extract_json_block(raw) if raw else None
            if parsed is not None:
                return parsed, "gpt-4.1-mini"
        gem_default = getattr(config, "DEFAULT_GEMINI_MODEL", "gemini-3.5-flash")
        raw = _call_gemini(gem_default, system_prompt, user_prompt, temperature, json_mode=True)
        parsed = _extract_json_block(raw) if raw else None
        return (parsed, gem_default) if parsed is not None else (None, "offline")

    raw = _call_gemini(chosen, system_prompt, user_prompt, temperature, json_mode=True)
    parsed = _extract_json_block(raw) if raw else None
    if parsed is not None:
        return parsed, chosen
    raw = _call_openai("gpt-4.1-mini", system_prompt, user_prompt, temperature, json_mode=True)
    parsed = _extract_json_block(raw) if raw else None
    return (parsed, "gpt-4.1-mini") if parsed is not None else (None, "offline")


def call_gemini_text(
    system_prompt: str,
    user_prompt: str,
    temperature: float = config.GEMINI_TEMPERATURE,
    model_override: str | None = None,
) -> str | None:
    text, _ = call_llm_text(system_prompt, user_prompt, temperature=temperature, model_override=model_override)
    return text


def call_gemini_json(
    system_prompt: str,
    user_prompt: str,
    temperature: float = config.GEMINI_TEMPERATURE,
    model_override: str | None = None,
) -> dict | None:
    parsed, _ = call_llm_json(system_prompt, user_prompt, temperature=temperature, model_override=model_override)
    return parsed
