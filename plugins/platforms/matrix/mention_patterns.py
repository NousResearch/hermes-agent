"""Matrix ``mention_patterns``: opt-in regex wake words that count as addressing the bot.

By default a room message addresses the bot through ``m.mentions.user_ids``, a pill to the bot's
MXID, the full ``@bot:server`` MXID, or the MXID localpart as a whole word. A plain display name
that differs from the localpart (``Ada, what's due?`` for ``@helper-bot:server``) is not matched;
``mention_patterns`` (Telegram/WhatsApp/DingTalk parity) is how an operator turns such names on.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from gateway.platforms._shared import get_scoped_secret
from gateway.platforms.helpers import compile_mention_patterns

logger = logging.getLogger(__name__)


def compile_matrix_mention_patterns(config: Any) -> list[re.Pattern]:
    """Scoped ``MATRIX_MENTION_PATTERNS`` → ``matrix.mention_patterns`` (YAML) → none.

    Only the env rung is a serialized string (a JSON list, else newline- or comma-separated); a
    YAML string is one literal pattern, so regexes with commas (``a{1,3}``) survive in YAML.
    """
    env_raw = str(get_scoped_secret("MATRIX_MENTION_PATTERNS", "") or "").strip()
    if env_raw:
        try:
            patterns = json.loads(env_raw)
        except ValueError:
            sep = "\n" if "\n" in env_raw else ","
            patterns = [part.strip() for part in env_raw.split(sep) if part.strip()]
    else:
        patterns = (getattr(config, "extra", None) or {}).get("mention_patterns")
    if patterns is None:
        return []
    return compile_mention_patterns(
        patterns, log_prefix="matrix", platform_label="matrix", display_label="Matrix", logger_=logger)


def matches_mention_patterns(adapter: Any, body: str) -> bool:
    """True when a configured wake-word pattern matches the plain-text body."""
    return bool(body) and any(p.search(body) for p in getattr(adapter, "_mention_patterns", ()))
