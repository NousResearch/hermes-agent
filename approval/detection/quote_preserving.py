"""Normalization that keeps escapes and quotes, for the quote-aware passes of :mod:`approval.detection.patterns`."""

import re
import unicodedata

from approval.detection.parser_budget import _scan_shell
from utils.text import strip_ansi

# Unicode chars whose NFKC fold produces a quote, backslash, or backtick (` U+1FEF, ﹨ U+FE68,
# ＂ U+FF02, ＇ U+FF07, ＼ U+FF3C, ｀ U+FF40): left unfolded before quote-aware scans so fullwidth
# quotes stay literal while fullwidth separators and letters (（reboot）, echo hi；reboot) still fold.
_NON_QUOTE_NFKC_RUN_RE = re.compile(r"[^\u1fef\ufe68\uff02\uff07\uff3c\uff40]+")
_UNQUOTED_IFS_RE = re.compile(r"\$\{IFS\b[^}\"'\\]*\}|\$IFS\b")


def _strip_continuations_and_unquoted_ifs(text: str, start: int = 0, end: int | None = None) -> str:
    """Drop backslash-newline continuations outside single quotes and collapse unquoted ``$IFS``
    to a space, recursing into ``$(...)`` and backticks."""
    limit = len(text) if end is None else end
    out: list[str] = []
    skip_until = start
    for kind, i, j, quote in _scan_shell(text, start, limit, subst="uq", comments=True):
        if i < skip_until:
            continue
        if kind == "esc":
            nxt = text[i + 1]
            if nxt == "\n":
                continue
            if nxt == "\r" and j < limit and text[j] == "\n":
                skip_until = j + 1
                continue
            out.append(text[i:j])
        elif kind == "subst" and j > limit:  # mis-nested quotes: the caller copies what follows *end*
            out.append(text[i:limit])
            break
        elif kind == "subst":
            opener = 2 if text.startswith("$(", i) else 1
            out.append(text[i:i + opener])
            out.append(_strip_continuations_and_unquoted_ifs(text, i + opener, j - 1))
            out.append(text[j - 1:j])
        elif kind == "char" and quote is None and text[i] == "$" and (match := _UNQUOTED_IFS_RE.match(text, i, limit)):
            out.append(" ")
            skip_until = match.end()
        else:
            out.append(text[i:j])
    return "".join(out)


def normalize_preserving_quotes(command: str) -> str:
    """Normalization steps safe to run before quote-aware passes; escapes (``\\"``) and empty quotes
    stay intact for :func:`_normalize_command_for_detection` afterward."""
    cleaned = strip_ansi(command).replace("\x00", "")
    if not cleaned.isascii():
        cleaned = _NON_QUOTE_NFKC_RUN_RE.sub(lambda match: unicodedata.normalize("NFKC", match.group(0)), cleaned)
    if "\\\n" in cleaned or "\\\r\n" in cleaned or "$IFS" in cleaned or "${IFS" in cleaned:
        cleaned = _strip_continuations_and_unquoted_ifs(cleaned)
    return cleaned
