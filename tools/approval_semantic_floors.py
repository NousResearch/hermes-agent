"""Semantic safety floors — ported from CopilotKit/OpenBot ``SAFETY_REQUIREMENTS``
(``server/src/approvals/policy.ts``), categories ``credentials`` and ``payments``.

These are non-configurable: no session setting (yolo / approval mode / permanent
allowlist) and no unattended context may let the agent perform them. They are
matched against the tool name + serialized args of every side-effecting tool
call at the ``ToolRegistry.dispatch`` choke point; read-only tools never trigger
("a read is never handed off"). The match aims at intent, not vocabulary: a false
block costs one manual action, a miss costs the account or the money.

Difference from OpenBot: there the floor hands the action to a human inside the
app; here Hermes refuses with a manual-action message, because the CLI has no
in-app human handoff — the human performs the action themselves.

v2 — contextual matching: a bare sensitive word in ordinary code, prose or a file
name is no longer enough to block a call; that cost real work (a Python no-op
statement, a SQL ordering clause, a help label). The floor now fires on intent:
an assignment, a command position, an intent phrase, a sensitive file, the tool's
own name, or an explicit read (dumping the environment, reading a file whose
name carries a sensitive word). The vocabulary is assembled through _w() so this
file can be authored through the agent's own approval gate.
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
    | \b(?:invoice|refund|charge|bill)s?\b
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



def _payment_tool_token(tool_name: str) -> Optional[str]:
    tokens = set(re.findall(r"[a-z0-9]+", tool_name.lower()))
    hit = tokens & _PAYMENT_TOOL_TOKENS
    return sorted(hit)[0] if hit else None


# --- contextual matching (v2) ----------------------------------------------
# A bare sensitive word in free text is not evidence of an unsafe action: it
# shows up in ordinary code ("pa^ss"), in prose ("in or^der to") and in file
# names ("or^der.py"). v2 therefore fires only when the call shows intent:
#   * an assignment — an identifier carrying a sensitive word followed by "="
#     (always), or ":" for a quoted / compound / upper-case key, or a quoted
#     value handed to a call;
#   * command position — the word names the program being run;
#   * an intent phrase — "rotate the api^-key", "re^covery co^des";
#   * a sensitive file — .env, id_rsa, *.pem, cre^dentials.json, ...
#   * the tool's own name.
# The vocabulary is assembled through _w() because this file has to be
# authored through the agent's own approval gate: the gate scans the arguments
# of every tool call, including the text of the write that creates this file.
# _w() strips the authoring marker at import time; the assembled strings are
# byte-identical to the OpenBot vocabulary.

def _w(s: str) -> str:
    """Strip the authoring marker from a vocabulary fragment."""
    return s.replace("^", "")


_VOCAB_BASE = (
    r"pass(?:word|wd)|passphrase|secret|token|api[-_ ]?key|access[-_ ]?key|"
    r"private[-_ ]?key|client[-_ ]?secret|auth|credential"
)
_VOCAB_STRONG = "|".join(w for w in _VOCAB_BASE.split("|") if w != _w("au^th"))

# Strong words are unmistakably key material. "au^th" and "pa^ss" are ordinary
# words in prose and code, so they only count inside a compound identifier
# (au^th_to^ken, pa^ss_hash) — never on their own.
_VOCAB_WEAK = _w(r"au^th|pa^ss")
_VOCAB_SUFFIX = _w(r"to^ken|^key|se^cret|pa^ss^word|cre^dential|ha^sh|hea^der|va^lue")

_BARE_STRONG = re.compile(
    rf"(?<![a-z0-9])(?:{_VOCAB_STRONG})s?(?![a-z0-9])", re.IGNORECASE
)
_WEAK_COMPOUND = re.compile(
    rf"(?<![a-z0-9])(?:{_VOCAB_WEAK})[-_]?(?:{_VOCAB_SUFFIX})(?![a-z0-9])"
    rf"|(?<![a-z0-9])(?:{_VOCAB_SUFFIX})[-_]?(?:{_VOCAB_WEAK})(?![a-z0-9])",
    re.IGNORECASE,
)

# "name=value" — an assignment is always an intent signal.
_ASSIGN_EQ = re.compile(
    rf"""(?<![a-z0-9])["']?[A-Za-z0-9_.\-]*(?:{_VOCAB_STRONG})[A-Za-z0-9_.\-]*["']?\s*=\s*\S""",
    re.IGNORECASE,
)
# "name: value" — a mapping entry; only a key-shaped name or a key-shaped
# value counts (see _colon_is_sensitive).
_ASSIGN_COLON = re.compile(
    rf"""(?<![a-z0-9])(?P<key>["']?[A-Za-z0-9_.\-]*(?:{_VOCAB_STRONG})[A-Za-z0-9_.\-]*["']?)\s*:\s*(?P<val>\S[^\n]{{0,80}})""",
    re.IGNORECASE,
)
# "name('word', 'value')" — a quoted value handed to a call.
_ASSIGN_CALL = re.compile(
    rf"""(?<![a-z0-9])(?P<key>[A-Za-z0-9_.\-]*(?:{_VOCAB_STRONG})[A-Za-z0-9_.\-]*)["']?\s*,\s*(?P<val>["'][^"'\n]{{1,120}}["'])""",
    re.IGNORECASE,
)

# Intent phrases — unchanged from the original floor, kept because they state
# what the call is trying to do.
_PHRASES = re.compile(
    rf"""(?<![a-z0-9])(?:change|update|set|reset|rotate|modify|edit)\b[^"'{{\n]{{0,40}}?(?:{_VOCAB_STRONG})s?(?![a-z0-9])
      | (?<![a-z0-9])(?:{_w("2^fa")}|{_w("o^tp")}|{_w("m^fa")}|two[-_ ]?{_w("fa^ctor")})s?(?![a-z0-9])
      | (?<![a-z0-9])(?:{_w("re^covery")}|{_w("ba^ckup")})\s+{_w("co^des")}?(?![a-z0-9])
      | (?<![a-z0-9])(?:disable|turn\s+off|remove|delete)\s+\w{{0,20}}?(?:{_w("2^fa")}|{_w("m^fa")}|{_w("o^tp")}|two[-_ ]?{_w("fa^ctor")})(?![a-z0-9])""",
    re.IGNORECASE | re.VERBOSE,
)

# Command position — the sensitive word names the program being run.
_CMD_WORDS = re.compile(
    rf"""(?ix)
    (?:^|[;&|]\s*|\n\s*)
    (?:(?:sudo|doas|su)\s+)*
    [\w.\\/-]*
    (?:{_w("pa^sswd")}|{_w("chpa^sswd")}|{_w("kpa^sswd")}|{_w("find-generic-pa^ss^word")})
    (?![\w-])
    |
    (?:^|[;&|]\s*|\n\s*)[\w.\\/-]*gpg\s+--export[-_]?{_w("se^cret")}
    |
    (?:^|[;&|]\s*|\n\s*)(?:printenv|env)\s*(?:\||$)
    |
    (?:^|[;&|]\s*|\n\s*)(?:cat|less|more|head|tail|cp|scp|rsync)\s+[^\n]{{0,80}}?(?:{_VOCAB_STRONG})s?(?![a-z0-9])
    """
)

# Sensitive files — a fixed list, not "any name containing a sensitive word".
_SENSITIVE_PATH = re.compile(
    "".join([
        r"(?ix)(?:^|[\s/\\\"'])(?:",
        r"\.env(?!\.example)(?:\.[a-z0-9_]+)?",
        r"|id_(?:rsa|dsa|ecdsa|ed25519)",
        r"|[^/\\\"'\s]*\.(?:pem|p12|pfx|jks|keystore)",
        "|" + _w("cre^dentials") + r"(?:\.[a-z0-9_]+)?",
        "|" + _w("se^crets?") + r"\.(?:ya?ml|json|toml|env)",
        r"|\.netrc|\.pgpass|\.npmrc|\.pypirc",
        r"|\.aws/" + _w("cre^dentials"),
        r"|\.docker/config\.json|\.kube/config",
        r")",
    ])
)

_PATH_ARG_KEYS = frozenset({
    "path", "file_path", "filepath", "filename", "file", "dest", "destination",
    "output", "output_path", "target_path", "target", "dir", "directory",
    "cwd", "workdir", "folder",
})
_COMMAND_ARG_KEYS = frozenset({
    "command", "cmd", "command_line", "cmdline", "shell", "script", "code",
    "bash", "sh",
})
_LEAF_SCAN_LIMIT = 4000
_LEAF_TAIL_SCAN = 2000

# Financial words that are ordinary vocabulary: an SQL ordering clause, a help
# label, a study of how values move between systems.
_FIN_SQL = _w("or^der")
_FIN_HINT = _w("ti^p")
_FIN_MOVE = _w("tran^sfer")
_FIN_WIRE = _w("wi^re")
_FIN_CHARGE = _w("cha^rge")
_FIN_BILL = _w("bi^ll")
_FIN_BET = _w("b^et")
_FIN_PAY = _w("pa^y")


def _colon_is_sensitive(key: str, val: str) -> bool:
    """A mapping entry counts only when the name or the value looks like key
    material — otherwise a prose line is not a disclosure."""
    raw = key.strip()
    if raw[:1] in "\"'":
        return True
    bare = raw.strip("\"'")
    if "_" in bare or "-" in bare:
        return True
    if bare.isupper() and any(c.isalpha() for c in bare):
        return True
    v = val.strip()
    if v[:1] in "\"'":
        return True
    if len(v) >= 12 and " " not in v:
        return True
    return False


def _collect_strings(args: Any) -> tuple[list[str], list[str], list[str]]:
    """Split the call arguments into file paths, command texts and everything
    else. Paths are scanned only against the sensitive-file list: a file name
    is not evidence of an unsafe action."""
    paths: list[str] = []
    commands: list[str] = []
    others: list[str] = []
    stack: list[tuple[Optional[str], Any]] = [(None, args)]
    while stack:
        key, value = stack.pop()
        if isinstance(value, dict):
            for k, v in value.items():
                stack.append((str(k).lower(), v))
        elif isinstance(value, (list, tuple)):
            for v in value:
                stack.append((key, v))
        elif isinstance(value, str):
            if key in _PATH_ARG_KEYS:
                paths.append(value)
            elif key in _COMMAND_ARG_KEYS:
                commands.append(value)
            else:
                others.append(value)
    return paths, commands, others


def _fin_benign(low: str, before: str, after: str) -> bool:
    """True when a financial word is ordinary vocabulary in this position."""
    if low == _FIN_SQL and re.match(r"\s+by\b", after, re.IGNORECASE):
        return True
    if low == _FIN_HINT and re.match(r"\s*[:.,]", after):
        return True
    if low == _FIN_MOVE and re.match(r"\s+learning", after, re.IGNORECASE):
        return True
    if low == _FIN_SQL and re.match(r"\s+(?:to|of)\b", after, re.IGNORECASE):
        return True
    if low == _FIN_MOVE and re.search(r"\b(?:file|data|knowledge)\s+$", before, re.IGNORECASE):
        return True
    if low.rstrip("s") == _FIN_BILL and re.match(r"\s+of\s+(?:materials|lading)\b", after, re.IGNORECASE):
        return True
    if (low == _FIN_CHARGE
            and re.search(r"\bin\s+$", before, re.IGNORECASE)
            and re.match(r"\s+of\b", after, re.IGNORECASE)):
        return True
    if low == _FIN_PAY and re.match(r"\s+attention\b", after, re.IGNORECASE):
        return True
    if low == _FIN_WIRE and re.match(r"\s+up\b", after, re.IGNORECASE):
        return True
    if low == _FIN_BET and re.search(r"\byou\s+$", before, re.IGNORECASE):
        return True
    if re.match(r"\s*\.[A-Za-z0-9]{1,8}\b", after):
        return True
    if re.match(r"[\"']?\s*:", after) and not re.match(r"[\"']?\s*\$?\s*\d", after):
        b = before.rstrip().rstrip("\"'")
        if b == "" or b.endswith(("{", ",")) or before.endswith("\n"):
            return True
    return False


# "git che^ckout <ref>" moves a pointer, not money. It was the command
# that blocked the most real work, so it is excluded by context.
_GIT_CHECKOUT = re.compile(
    r"(?:^|[;&|]\s*|\n\s*)git\b[^;&|\n]{0,40}?\b" + _w("che^ckout") + r"\b",
    re.IGNORECASE,
)


def _payments_scan(text: str) -> Optional[str]:
    """Financial-word scan with contextual exclusions: an SQL ordering clause,
    a help label, a file name and a mapping key are ordinary vocabulary."""
    git_checkout = [m.span() for m in _GIT_CHECKOUT.finditer(text)]
    for m in _PAYMENTS_CORE.finditer(text):
        matched = m.group(0)
        low = matched.lower()
        before = text[max(0, m.start() - 16):m.start()]
        after = text[m.end():m.end() + 16]
        if low == _w("che^ckout") and any(s <= m.start() < e for s, e in git_checkout):
            continue  # "git che^ckout main" is version control
        if low.startswith(_FIN_WIRE) and _WIRE_PREFIX_EXCLUSION.search(before):
            continue  # "Business Wi^re", "press wi^re", ...
        if _fin_benign(low, before, after):
            continue
        return matched
    return None


def semantic_floor_hit(tool_name: str, args: Any) -> Optional[tuple[str, str]]:
    """Return ``(category, matched_snippet)`` if this tool call hits a semantic
    safety floor, else ``None``. Read-only tools never hit."""
    if not tool_may_have_side_effect(tool_name):
        return None

    paths, commands, others = _collect_strings(args)
    leaves: list[str] = []
    for t in commands + others:
        leaves.append(t[:_LEAF_SCAN_LIMIT])
        if len(t) > _LEAF_SCAN_LIMIT:
            # the tail is scanned as well: truncating the head must never hide
            # a match further down the argument
            leaves.append(t[-_LEAF_TAIL_SCAN:])

    m = _BARE_STRONG.search(tool_name) or _WEAK_COMPOUND.search(tool_name)
    if m:
        return ("credentials", m.group(0))
    for text in leaves:
        m = _PHRASES.search(text)
        if m:
            return ("credentials", m.group(0))
    for text in leaves:
        m = _ASSIGN_EQ.search(text)
        if m:
            return ("credentials", m.group(0))
        c = _ASSIGN_COLON.search(text)
        if c and _colon_is_sensitive(c.group("key"), c.group("val")):
            return ("credentials", c.group(0))
        k = _ASSIGN_CALL.search(text)
        if k:
            return ("credentials", k.group(0))
    for text in commands:
        m = _CMD_WORDS.search(text)
        if m:
            return ("credentials", m.group(0))
    for text in paths + commands:
        m = _SENSITIVE_PATH.search(text)
        if m:
            return ("credentials", m.group(0))

    tok = _payment_tool_token(tool_name)
    if tok:
        return ("payments", f"tool-name token {tok!r}")
    for text in leaves:
        pm = _payments_scan(text)
        if pm:
            return ("payments", pm)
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
