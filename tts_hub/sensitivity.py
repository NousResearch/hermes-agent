"""Conservative sensitive-text detection. A hit means LOCAL ENGINE ONLY (AivisSpeech).

Edge TTS sends text to a Microsoft online (unofficial) endpoint, so anything that looks
like a credential, an address, a phone number or private contact info must never reach it.
Reasons carry category names only — never the matched text.
"""

from __future__ import annotations

import dataclasses
import re
from typing import List, Optional, Tuple

# (rule name, compiled pattern) — ordered; every hit is reported by its rule name only.
_RULES: tuple[tuple[str, re.Pattern], ...] = (
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    (
        "api_key",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{20,}|sk-ant-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}"
            r"|gho_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,}|gls_[A-Za-z0-9-]{20,})\b"
        ),
    ),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[abpr]-[A-Za-z0-9-]{15,}\b")),
    (
        "bearer",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{2,}\b"),
    ),
    (
        "keyword_assignment",
        re.compile(
            r"(?i)(?:password|passwd|api[_-]?key|apikey|secret|token|credential)"
            r"\s*[:=＝]\s*\S"
        ),
    ),
    ("op_uri", re.compile(r"\bop://[^\s]+")),
    ("env_file", re.compile(r"(?<![A-Za-z0-9_])\.env(?![A-Za-z0-9_])")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("phone", re.compile(r"\b(?:0[789]0-\d{4}-\d{4}|0\d{1,2}-\d{3,4}-\d{4})\b")),
    ("postal_address", re.compile(r"〒\d{3}-\d{4}")),
    (
        "address",
        re.compile(
            r"(?:東京都|北海道|京都府|大阪府|(?:愛知|岐阜|三重|青森|岩手|宮城|秋田|山形|福島|茨城|栃木|群馬|埼玉|千葉|"
            r"神奈川|新潟|富山|石川|福井|山梨|長野|静岡|滋賀|兵庫|奈良|和歌山|鳥取|島根|岡山|広島|山口|徳島|香川|"
            r"愛媛|高知|福岡|佐賀|長崎|熊本|大分|宮崎|鹿児島|沖縄)県)[^\s。、]{3,30}(?:[区市町村郡])"
        ),
    ),
)


@dataclasses.dataclass(frozen=True)
class SensitiveVerdict:
    sensitive: bool
    reasons: tuple[str, ...]


def judge_text(text: str, manual_sensitive: bool = False) -> SensitiveVerdict:
    """Judge the ORIGINAL text (before shaping): shaping strips context, not risk."""
    if manual_sensitive:
        return SensitiveVerdict(sensitive=True, reasons=("manual",))
    hits: list[str] = []
    for category, pattern in _RULES:
        if pattern.search(text or ""):
            hits.append(category)
    return SensitiveVerdict(sensitive=bool(hits), reasons=tuple(hits))


def first_match(text: str) -> Optional[str]:
    """First matching category, or None (for logging)."""
    verdict = judge_text(text)
    return verdict.reasons[0] if verdict.reasons else None
