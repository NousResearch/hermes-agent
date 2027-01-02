"""Wordings that say the endpoint does not have the requested model (sibling of ``error_classifier``).

The failover path and the delegation batch notice ask the same question of an error text, so both read
it here and cannot drift apart.
"""

from __future__ import annotations

import re

# "no endpoints found that support tool use" is OpenRouter's 404 when no endpoint supports tool
# calling: model_not_found triggers fallback instead of burning retries.
_MODEL_NOT_FOUND_PATTERNS = (
    "is not a valid model", "invalid model", "model not found", "model_not_found", "does not exist",
    "no such model", "unknown model", "unsupported model", "no endpoints found that support tool use",
    "openrouter catalog",
    # Nous 404 when the provider retires a :free route — the slug is dead for every
    # credential, so fall back instead of burning retries (#123180). Unlike the free-tier
    # billing wording, the account's balance/tier is not what rejected the call.
    "is no longer free",
)
# llama.cpp's router (and several OpenAI-compatible servers) put the requested id between "model"
# and "not found" — ``model 'Foo-Q4_K_M' not found`` — which no plain substring above matches, so
# the 400 fell through to format_error ("rejected as malformed") for a model that simply isn't
# served. Anchored on a quoted id after the word "model" so ``tool 'x' not found`` stays a
# request-shape error. A regex entry in a rule's pattern list is honoured by ``_first_match``.
_QUOTED_MODEL_NOT_FOUND = re.compile(r"\bmodel\s+['\"`][^'\"`]+['\"`]\s+(?:was\s+)?not\s+found")
_MODEL_NOT_FOUND_MATCHERS = _MODEL_NOT_FOUND_PATTERNS + (_QUOTED_MODEL_NOT_FOUND,)


def is_llama_swap_missing_model(error: dict) -> bool:
    """Match llama-swap's unrouted-model 404 payload, not a generic ``not_found`` (#164015)."""
    return (
        error.get("type") == "invalid_request_error"
        and error.get("code") == "not_found"
        and error.get("param") is None
        and error.get("message") == "no router for requested model"
    )


def names_missing_model(text: str) -> bool:
    """True when lowercased ``text`` says the endpoint does not have the requested model."""
    return any(p.search(text) if isinstance(p, re.Pattern) else p in text for p in _MODEL_NOT_FOUND_MATCHERS)
