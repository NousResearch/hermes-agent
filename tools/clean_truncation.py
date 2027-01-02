"""Shorten tool output without leaving part of a secret at the cut (see ``agent.redaction.cut``).

A module of its own: a process kept open across an update still holds the old ``tools.results``.
"""

import re
from typing import Any

from agent.redaction.cut import Hide, clean_cut, hidden_near, join_cut, seal

_CLIPPED_STDERR_RE = re.compile(r"\n\n\.\.\. \[OUTPUT TRUNCATED - (\d+) chars of stderr omitted\] \.\.\.\n\Z")


def truncate_middle(text: str, max_chars: int, hide: Hide, *, label: str = "OUTPUT") -> str:
    """``tools.results.truncate_head_tail`` for text that *hide* goes over afterwards: a secret at a cut is
    left out whole and counted as omitted."""
    if len(text) <= max_chars:
        return text
    from agent.redaction.exact_stream import redact_exact_values  # health: allow PLC0415 -- as on main: not loaded with this module
    from tools.results import head_tail_split, truncation_notice  # health: allow PLC0415 -- as on main: not loaded with this module
    text = redact_exact_values(text)
    if len(text) <= max_chars:
        return text
    head, tail = head_tail_split(max_chars)
    start = len(text) - tail
    secret = hidden_near(text, head, hide) or hidden_near(text, start, hide)
    if secret:
        head, start = clean_cut(text, head, hide, keep="head"), clean_cut(text, start, hide, keep="tail")
    notice = truncation_notice(start - head, len(text), label=label)
    return join_cut(text[:head], notice, text[start:], secret, hide)


def capped_spill(saved: str, after: str, notice: str, hide: Hide) -> str:
    """*saved*, a file's text that ends with *notice* where its size cap cut it, without the part of a secret
    that goes on in *after*, the text behind the cap."""
    if not after or not saved.endswith(notice):
        return saved
    text = saved.removesuffix(notice)
    after = after.replace("\r\n", "\n").replace("\r", "\n")  # as reading the file did
    return text[:clean_cut(text + after, len(text), hide, keep="head")] + notice


def captured_stream(payload: dict[str, Any], name: str) -> str:
    """A code cell's ``stdout`` or ``stderr``, without the part of a secret the runner's clip went through."""
    text, after = str(payload.get(name, "")), str(payload.get(f"{name}_after") or "")
    if not after:
        return text
    notice = _CLIPPED_STDERR_RE.search(text) if name == "stderr" else None
    end = notice.start() if notice else len(text)
    from agent.redact import redact_code_output  # health: allow PLC0415 -- as on main: not loaded with this module
    shown = seal("", text[:end], after, redact_code_output)
    if not notice:
        return shown
    return shown + notice.group().replace(notice[1], str(int(notice[1]) + end - len(shown)))
