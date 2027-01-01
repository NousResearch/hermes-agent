"""A LiteLLM-style gateway refusing a request because a spending budget on it is used up (sibling of ``error_classifier``).

The HTTP status does not identify it: releases answer 400 (v1.60), 429 (up to v1.103) or 422 (v1.104 on), and
``litellm_settings.budget_exceeded_status_code`` changes it. ``error.code`` is that status as a string, so the
refusal is named by ``error.type``, or by ``error.litellm_error_type`` on the Anthropic Messages routes, whose
``type`` is Anthropic's own. One of those refusals (a tag budget added by a guardrail) carries neither, only the
sentence. Sources: docs.litellm.ai/docs/proxy/budget_exceeded_errors and /error_reference, ``litellm/exceptions.py``
(``BudgetExceededError``), ``litellm/proxy/auth/auth_exception_handler.py``.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

_BUDGET_EXCEEDED = "budget_exceeded"
# 403 is absent: relays reuse billing codes for plain permission refusals there (#146649). None: no HTTP status known.
_STATUSES = frozenset({None, 400, 402, 422, 429})
# Only as the start of the message: a validation error can quote the user's own text further in.
_SENTENCES = ("budget has been exceeded!", "exceededbudget:")


def is_spent_gateway_budget(status: Optional[int], error: Mapping[str, Any]) -> bool:
    """Whether ``error`` (the body's error object) says a budget set on the gateway is used up."""
    if status not in _STATUSES:
        return False
    named = (error.get(key) for key in ("type", "code", "litellm_error_type"))
    return any(isinstance(value, str) and value.strip().lower() == _BUDGET_EXCEEDED for value in named) or str(
        error.get("message") or "").strip().lower().startswith(_SENTENCES)
