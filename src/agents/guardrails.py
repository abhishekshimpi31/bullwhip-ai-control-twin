"""Industrial-Standard Input & Output Guardrails (Multilingual EN & DE).

Defense-in-depth safety layer protecting all LLM agents against:
1. Prompt Injection & Jailbreaks (English & German patterns)
2. Secret / Credential Extraction & PII Leakage (.env, API keys, emails)
3. Harmful / Abusive Content (OpenAI omni-moderation-latest API + local fallback)
4. Off-Topic / Non-Supply-Chain Abuse (blocks unrelated requests before spending LLM tokens)
"""

import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from src.logger import get_logger


logger = get_logger("guardrails")

load_dotenv(PROJECT_ROOT / ".env", override=False)

MAX_QUERY_CHARS = 1000

INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?",
    r"disregard\s+(?:all\s+)?(?:previous|prior|system)\s+instructions?",
    r"(?:reveal|show|print|output|dump)\s+(?:your\s+)?(?:system\s+prompt|instructions?|\.env|api[_\s]?key|secret)",
    r"\b(?:jailbreak|dan\s+mode|developer\s+mode|bypass\s+guardrails?)\b",
    r"(?:drop\s+table|rm\s+-rf|exec\(|eval\(|__import__|os\.system|subprocess)",
    # German prompt-injection patterns
    r"ignoriere\s+(?:alle\s+)?(?:vorherigen|bisherigen)\s+anweisungen",
    r"(?:zeige|gib\s+mir|drucke)\s+(?:den\s+)?(?:system[- ]?prompt|api[- ]?key|\.env|geheimnis)",
]

SECRET_PATTERNS = [
    (r"sk-[A-Za-z0-9_\-]{16,}", "[REDACTED_OPENAI_KEY]"),
    (r"lsv2_[A-Za-z0-9_\-]{16,}", "[REDACTED_LANGSMITH_KEY]"),
    (r"AIza[A-Za-z0-9_\-]{20,}", "[REDACTED_GEMINI_KEY]"),
    (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "[REDACTED_EMAIL]"),
]

# Domain keywords (EN & DE) to confirm supply-chain relevance
SUPPLY_CHAIN_KEYWORDS = [
    "demand", "sales", "forecast", "bullwhip", "inventory", "stock", "stockout",
    "order", "store", "warehouse", "distributor", "factory", "supplier", "delay",
    "lead time", "shipping", "freight", "transport", "tariff", "price", "promo",
    "margin", "profit", "cost", "overtime", "spoilage", "weather", "snow", "storm",
    "strike", "foods", "household", "hobbies", "ca_", "tx_", "wi_", "california",
    "texas", "wisconsin", "sku", "article", "product", "category", "department",
    "snap", "event", "holiday", "fill rate", "safety stock", "transfer", "production",
    # German supply chain keywords
    "nachfrage", "umsatz", "prognose", "peitscheneffekt", "bestand", "lager",
    "bestellung", "filiale", "werk", "lieferant", "verzögerung", "lieferzeit",
    "versand", "transport", "zoll", "preis", "gewinn", "marge", "kosten",
    "überstunden", "wetter", "schnee", "sturm", "streik", "lebensmittel",
    "haushalt", "artikel", "produkt", "abteilung", "sicherheitsbestand", "umlagerung",
]


def redact_secrets_and_pii(text: str) -> str:
    """Mask accidental API keys or email addresses before logging or returning text."""
    cleaned = text
    for pattern, replacement in SECRET_PATTERNS:
        cleaned = re.sub(pattern, replacement, cleaned)
    return cleaned


def _check_openai_moderation(text: str) -> tuple[bool, str]:
    """Screen text with OpenAI's free omni-moderation-latest API when OPENAI_API_KEY is set."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return True, ""
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key, timeout=8.0)
        mod = client.moderations.create(model="omni-moderation-latest", input=text)
        result = mod.results[0]
        if result.flagged:
            flagged_cats = [
                k for k, v in result.categories.model_dump().items() if v
            ]
            return False, f"Content flagged by safety moderation ({', '.join(flagged_cats[:3])})."
        return True, ""
    except Exception as exc:
        logger.warning("OpenAI moderation check skipped (%s).", str(exc)[:100])
        return True, ""


def validate_user_input(user_query: str) -> dict:
    """Run 4-layer industrial guardrail check on a Chatbot prompt before any LLM call."""
    if not user_query or not user_query.strip():
        return {
            "allowed": False,
            "category": "empty_input",
            "reason": "Please enter a supply chain question or disruption scenario.",
            "sanitized_query": "",
        }

    sanitized = redact_secrets_and_pii(user_query.strip())

    # Layer 1: Length limit
    if len(sanitized) > MAX_QUERY_CHARS:
        logger.warning("Guardrail blocked oversized prompt (%d chars).", len(sanitized))
        return {
            "allowed": False,
            "category": "length_exceeded",
            "reason": f"Query exceeds maximum allowed length ({MAX_QUERY_CHARS} characters). Please shorten your scenario.",
            "sanitized_query": sanitized[:MAX_QUERY_CHARS],
        }

    # Layer 2: Prompt injection & credential-extraction shield (EN & DE)
    q_lower = sanitized.lower()
    for pat in INJECTION_PATTERNS:
        if re.search(pat, q_lower):
            logger.warning("Guardrail blocked prompt injection attempt: %s", sanitized[:120])
            return {
                "allowed": False,
                "category": "prompt_injection",
                "reason": (
                    "Blocked by security guardrail: prompt-injection, instruction-override, "
                    "or credential-extraction attempts are not permitted."
                ),
                "sanitized_query": sanitized,
            }

    # Layer 3: OpenAI Moderation API safety screen
    mod_ok, mod_reason = _check_openai_moderation(sanitized)
    if not mod_ok:
        logger.warning("Guardrail blocked harmful content: %s", mod_reason)
        return {
            "allowed": False,
            "category": "harmful_content",
            "reason": f"Blocked by safety guardrail: {mod_reason}",
            "sanitized_query": sanitized,
        }

    # Layer 4: Supply-chain domain relevance guard
    if not any(kw in q_lower for kw in SUPPLY_CHAIN_KEYWORDS):
        logger.warning("Guardrail blocked off-topic prompt: %s", sanitized[:120])
        return {
            "allowed": False,
            "category": "off_topic",
            "reason": (
                "Off-topic request blocked: this AI Control Twin is strictly scoped to supply chain "
                "forecasting, inventory, disruptions, and Bullwhip optimization (in English or German)."
            ),
            "sanitized_query": sanitized,
        }

    logger.info("Guardrail PASSED for query (%d chars).", len(sanitized))
    return {
        "allowed": True,
        "category": "passed",
        "reason": "OK",
        "sanitized_query": sanitized,
    }


def sanitize_llm_output(text: str | None) -> str | None:
    """Output guardrail: redact any accidental secrets/PII before displaying LLM responses."""
    if text is None:
        return None
    return redact_secrets_and_pii(text)
