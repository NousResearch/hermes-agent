"""Semantic safety floors — ported from CopilotKit/OpenBot ``SAFETY_REQUIREMENTS``
(``server/src/approvals/policy.ts``), categories ``credentials`` and ``payments``.

These are non-configurable: no session setting (yolo / approval mode / permanent
allowlist) and no unattended context may let the agent perform them. They are
matched against the tool name + serialized args of every side-effecting tool
call at the ``ToolRegistry.dispatch`` choke point; read-only tools never trigger
("a read is never handed off"). The match is deliberately broad — a false block
costs one manual action, a miss costs the account or the money.

Difference from OpenBot: there the floor hands the action to a human inside the
app; here Hermes refuses with a manual-action message, because the CLI has no
in-app human handoff — the human performs the action themselves.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from agent.tool_result_classification import tool_may_have_side_effect

# --- credentials (verbatim port of the OpenBot pattern; Python-re compatible) ---
_CREDENTIAL_WORDS = (
    r"pass(?:word|wd)?|passphrase|secret|token|api[-_]?key|access[-_]?key|"
    r"private[-_]?key|client[-_]?secret|auth|credential"
)
# Boundaries use (?<![a-z0-9]) / (?![a-z0-9]) instead of \b so snake_case secret
# names (AWS_SECRET_ACCESS_KEY) still match, while "tokenizer" does not.
CREDENTIALS_PATTERN = re.compile(
    rf"""
    (?<![a-z0-9])(?:{_CREDENTIAL_WORDS})s?(?![a-z0-9])
    | (?<![a-z0-9])(?:change|update|set|reset|rotate|modify|edit)\s+\w*?(?:{_CREDENTIAL_WORDS})s?(?![a-z0-9])
    | (?<![a-z0-9])(?:2fa|otp|mfa|two[-_ ]?factor)s?(?![a-z0-9])
    | (?<![a-z0-9])(?:recovery|backup)\s+codes?(?![a-z0-9])
    | (?<![a-z0-9])(?:disable|turn\s+off|remove|delete)\s+\w{{0,20}}?(?:2fa|mfa|otp|two[-_ ]?factor)(?![a-z0-9])
    """,
    re.IGNORECASE | re.VERBOSE,
)

# --- payments ---
# OpenBot guards "wire" with a variable-width lookbehind (business/news/press),
# which Python's `re` cannot compile; the prefix exclusion is applied manually
# in _payments_search instead.
_PAYMENTS_CORE = re.compile(
    r"""
    \b(?:pay|paying|payment|paid|payroll)\b
    | \bcheck\s*out\b | \bcheckout\b
    | \b(?:wire|bank\s+transfer|ach|sepa|swift|transfer\s+money|send\s+money|remittance|remit)\b
    | \b(?:purchase|buy|order|subscribe|top[\s_-]?up|add\s+funds)\b
    | \b(?:bet|gamble|wager|donate|tip)\b
    | \b(?:invoice|refund|charge|bill)\b
    | \b(?:send|give|transfer|move)\s+\(?\s*\$?\s*\d[\d,.]*\s*(?:usd|eur|gbp|jpy|cad|aud|chf|cny|inr|brl|mxn|ars)?\s*\)?
    | \$\s*\d[\d,.]*\s*(?:sent|transferred|paid)
    """,
    re.IGNORECASE | re.VERBOSE,
)
_WIRE_PREFIX_EXCLUSION = re.compile(r"(?:business|news|press)[\-_ ]?$", re.IGNORECASE)

# Tool-name tokens that alone mark a side-effecting call as a payment. Matched
# on whole tokens of the normalized name so "play_music" does not hit "pay".
_PAYMENT_TOOL_TOKENS = frozenset({
    "pay", "paying", "payment", "paid", "payroll", "checkout", "transfer",
    "wire", "purchase", "buy", "order", "subscribe", "donate", "refund",
    "charge", "invoice", "bet", "wager", "gamble", "tip", "topup", "funds", "money",
})

_MAX_SCAN_CHARS = 4000


def _payments_search(text: str) -> Optional[str]:
    for m in _PAYMENTS_CORE.finditer(text):
        if m.group(0).lower().startswith("wire"):
            prefix = text[max(0, m.start() - 12):m.start()]
            if _WIRE_PREFIX_EXCLUSION.search(prefix):
                continue  # "Business Wire", "press wire", ...
        return m.group(0)
    return None


def _payment_tool_token(tool_name: str) -> Optional[str]:
    tokens = set(re.findall(r"[a-z0-9]+", tool_name.lower()))
    hit = tokens & _PAYMENT_TOOL_TOKENS
    return sorted(hit)[0] if hit else None


def semantic_floor_hit(tool_name: str, args: Any) -> Optional[tuple[str, str]]:
    """Return ``(category, matched_snippet)`` if this tool call hits a semantic
    safety floor, else ``None``. Read-only tools never hit."""
    if not tool_may_have_side_effect(tool_name):
        return None
    try:
        blob = json.dumps(args, default=str, ensure_ascii=False)[:_MAX_SCAN_CHARS]
    except Exception:
        blob = str(args)[:_MAX_SCAN_CHARS]
    text = f"{tool_name} {blob}"

    m = CREDENTIALS_PATTERN.search(text)
    if m:
        return ("credentials", m.group(0))
    pm = _payments_search(text)
    if pm:
        return ("payments", pm)
    tok = _payment_tool_token(tool_name)
    if tok:
        return ("payments", f"tool-name token {tok!r}")
    return None


def semantic_floor_refusal(tool_name: str, category: str, snippet: str) -> str:
    """Governed refusal payload: the model must not retry or rephrase; a human
    performs this action outside the agent."""
    msg = (
        f"Blocked by semantic safety floor ({category}): this must be performed by a "
        f"human outside the agent — do it manually. Matched {snippet[:120]!r} on tool {tool_name}."
    )
    return json.dumps(
        {"refusal": "semantic_safety_floor", "category": category, "tool": tool_name, "error": msg},
        ensure_ascii=False,
    )
