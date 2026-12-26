"""Deterministic per-app blocklist for the computer_use tool.

Matching is token-sequence based, not substring: an app name and a pattern are both split on
non-alphanumeric runs and a pattern matches only as a consecutive token subsequence. So the default
pattern ``kraken`` blocks the Kraken trading app ("Kraken", "Kraken Pro") but never GitKraken (one
token, ``gitkraken``), and ``ledger live`` blocks "Ledger Live" without touching a "Ledger" spreadsheet.
tool.py checks the requested ``app=`` before any approval prompt or backend call; the backend then checks the
window it resolved (an alias, an exact pid/window_id or the frontmost one) before reading, raising or arming it.
This governs the computer_use surface only (the terminal is a separate, separately-approved surface).

Config (config.yaml, ``computer_use``):
- ``blocked_apps``: list of extra patterns to deny (same token matching).
- ``unblocked_apps``: list of patterns exempted from the built-in sensitive list (false-positive valve).
- ``block_sensitive_apps``: gate for the built-in list below (default True).
"""

from __future__ import annotations

import contextlib
import json
import re
import unicodedata
from collections.abc import Sequence
from typing import Any, Optional

# Built-in sensitive-app patterns (gated by computer_use.block_sensitive_apps, default ON).
# Trading/brokerage and cryptocurrency apps, plus credential vaults, where a single misdirected click
# or paste is unrecoverable.
_DEFAULT_SENSITIVE_PATTERNS: tuple[str, ...] = (
    # investment / trading / brokerage
    "robinhood", "coinbase", "binance", "kraken", "webull", "etrade", "e trade",
    "interactive brokers", "fidelity investments", "charles schwab", "thinkorswim",
    "trader workstation",
    # cryptocurrency wallets
    "ledger live", "ledgerlive", "ledger wallet", "trezor", "exodus", "electrum", "metamask", "sparrow wallet",
    # credential vaults / password managers
    "1password", "bitwarden", "keepass", "keepass2", "keepassxc", "lastpass", "dashlane",
    "keychain access", "passwords", "seahorse",
)


def _cfg() -> dict[str, Any]:
    """The ``computer_use`` config block ({} when unreadable) — unreadable config keeps the DEFAULT
    sensitive list active (fail closed), since only explicit config can widen access."""
    with contextlib.suppress(Exception):
        # health: allow PLC0415 -- computer_use import stays light; config loads at call time
        from hermes_cli.config import load_config
        return (load_config() or {}).get("computer_use") or {}
    return {}


def _tokens(name: str) -> list[str]:
    """Words of any script; normalized, as macOS can store an accented name decomposed."""
    return [t for t in re.split(r"[\W_]+", unicodedata.normalize("NFKC", str(name)).casefold()) if t]


def _matches(app_tokens: Sequence[str], pattern: str) -> bool:
    """True when the pattern's tokens appear as a consecutive subsequence of the app's tokens."""
    pat = _tokens(pattern)
    if not pat or len(pat) > len(app_tokens):
        return False
    return any(list(app_tokens[i:i + len(pat)]) == pat for i in range(len(app_tokens) - len(pat) + 1))


def _str_list(value: Any) -> list[str]:
    """A config list; a plain string is a list of one."""
    value = [value] if isinstance(value, str) else value
    return [str(v) for v in value if str(v).strip()] if isinstance(value, (list, tuple)) else []


def blocked_app_match(app_name: Optional[str]) -> Optional[str]:
    """The pattern blocking *app_name*, or None. Unknown/empty names fail open (the sticky-target
    guard in tool.py re-checks once a capture names the target)."""
    app_tokens = _tokens(app_name or "")
    if not app_tokens:
        return None
    cfg = _cfg()
    for pattern in _str_list(cfg.get("blocked_apps")):
        if _matches(app_tokens, pattern):
            return pattern
    if cfg.get("block_sensitive_apps", True):
        exempt = _str_list(cfg.get("unblocked_apps"))
        for pattern in _DEFAULT_SENSITIVE_PATTERNS:
            if _matches(app_tokens, pattern) and not any(_matches(app_tokens, e) for e in exempt):
                return pattern
    return None


def denial(app_name: Any, where: str) -> Optional[str]:
    """JSON refusal when *app_name* is blocklisted, else None."""
    name = app_name.strip() if isinstance(app_name, str) else ""
    if (pattern := blocked_app_match(name)) is None:
        return None
    return json.dumps({"error": f"app {name!r} is on the computer_use app blocklist (pattern {pattern!r}, {where})",
                       "code": "app_blocked",
                       "hint": "Sensitive apps (trading, crypto wallets, password managers) are denied by "
                               "default; computer_use.blocked_apps / unblocked_apps in config.yaml adjust the "
                               "list. Do not work around this via another app — ask the user."})


class AppBlocked(Exception):
    """The window a call resolved to belongs to a blocklisted app. ``str()`` is the JSON refusal."""
