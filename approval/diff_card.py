"""Structured change fields for the generic approval diff card.

One card renders a change as metadata plus a list of fields. Each field carries the value as it
was and as it will be, and a ``format`` that tells the client how to draw it:

- ``text``: plain before / after strings.
- ``code``: before / after code, drawn in monospace.
- ``diff``: a unified diff string (``diff``) and its ``partial`` flag, drawn as a diff.

The backend owns the diff: it builds the unified diff, masks secrets before cutting, and caps the
length. A client never diffs raw values itself. The same helpers serve the file-write card and the
cron job edit card, so redaction and truncation behave the same way in both.

This module is imported by ``tools/builtin/files/guards.py`` and ``tools/cronjob_consent.py``.
"""

from __future__ import annotations

import difflib
import itertools
import os
import re

from agent.redact import redact_approval_display
from utils.text import sanitize_display_text

# difflib can go quadratic, worst on short repeated lines; past either bound (current + proposed) the
# card shows the values instead of a diff, so a huge file cannot stall the approval before the user is asked.
MAX_DIFF_CHARS = 400_000
MAX_DIFF_LINES = 4_000
# The scrollable diff a client draws, not the text prompt.
FILE_DIFF_MAX_CHARS = 40_000

# ``KEY="several words"``: the shared redactor masks a value only up to its first space.
_QUOTED_VALUE_RE = re.compile(
    r"""(?<![\w.-])(?P<lead>(?:export[ \t]+)?[\w.-]++["']?[ \t]*[=:][ \t]*)(?P<value>"(?:\\.|[^"\\\n])*+"|'[^'\n]*+')""")


def _mask_quoted_phrase(match: re.Match[str]) -> str:
    """Mask a quoted phrase whole when the redactor would mask the same key holding one word. A value that
    runs a command stays: the person approving must see it."""
    lead, value = match["lead"], match["value"]
    joined = lead + "".join(value.split())
    if len(value.split()) < 2 or "$(" in value or "`" in value or redact_approval_display(joined, force=True) == joined:
        return match[0]
    return f"{lead}*** ({len(value.split())} words hidden)"


def redact_text(text: str) -> str:
    return redact_approval_display(_QUOTED_VALUE_RE.sub(_mask_quoted_phrase, sanitize_display_text(text)), force=True)


def redact_diff(diff: str) -> str:
    """``diff`` with secrets masked. Each run of added, removed or context lines is read without its
    markers: ``-password=*** is not a line that starts with a key, so the redactor would let it through."""
    out: list[str] = []
    for marker, run in itertools.groupby(diff.split("\n"), lambda line: line[:1] if line[:1] in ("+", "-", " ") else ""):
        out += [marker + line for line in redact_text("\n".join(line[len(marker):] for line in run)).split("\n")]
    return "\n".join(out)


def head_and_tail(text: str, cap: int, marker: str, joiner: str = "\n") -> str:
    """``text``, or its two ends around ``marker`` (``{hidden}`` = characters left out)."""
    if len(text) <= cap:
        return text
    half = cap // 2
    return f"{text[:half]}\n{marker.format(hidden=len(text) - 2 * half)}{joiner}{text[-half:]}"


def line_diff(old: str, new: str, context: int = 3) -> list[str] | None:
    """The unified diff without its ---/+++ header, or None when it is too large to build while the user
    waits. Only the region between the first and last change is compared, so a small edit in a huge file is
    still a diff. Lines go in without their endings: a last line lacking one cannot run into the next."""
    a, b = old.splitlines(), new.splitlines()
    same = len(os.path.commonprefix([a, b]))
    tail = len(os.path.commonprefix([a[same:][::-1], b[same:][::-1]]))
    start = max(0, same - context)
    a, b = (lines[start:len(lines) - max(0, tail - context)] for lines in (a, b))
    if (sum(map(len, a)) + sum(map(len, b)) > MAX_DIFF_CHARS
            or len(a) + len(b) > MAX_DIFF_LINES):
        return None
    diff = list(difflib.unified_diff(a, b, lineterm="", n=context))[2:]
    return [re.sub(r"(?<=[-+])\d+", lambda n: str(int(n[0]) + start), line) if line.startswith("@@") else line
            for line in diff]


def diff_display(diff: str) -> dict:
    """``{"diff": ..., "partial": ...}`` for a unified diff already masked: a long one keeps its head and tail."""
    if len(diff) <= FILE_DIFF_MAX_CHARS:
        return {"diff": diff, "partial": False}
    cut = diff.rfind("\n", 0, len(diff) - FILE_DIFF_MAX_CHARS // 2) + 1
    return {"diff": head_and_tail(diff, FILE_DIFF_MAX_CHARS, f" ⋯\n{diff[cut:cut + 1]}⋯", joiner=""),
            "partial": True}


def redact_card(card: dict, redact=redact_text) -> dict:
    """``card`` with every displayed string masked: title, summary, field labels and plain values,
    and facts. A ``diff`` value is left as it is: the builder masked it before cutting."""
    out = dict(card)
    for key in ("title", "summary"):
        if isinstance(out.get(key), str):
            out[key] = redact(out[key])
    fields = []
    for field in out.get("fields") or []:
        item = dict(field)
        for key in ("label", "before", "after"):
            if isinstance(item.get(key), str):
                item[key] = redact(item[key])
        fields.append(item)
    out["fields"] = fields
    out["facts"] = [{**fact, **{key: redact(str(fact.get(key) or "")) for key in ("label", "value")}}
                    for fact in out.get("facts") or []]
    return out


def text_field(key: str, label: str, before: str, after: str) -> dict:
    """A plain before / after field."""
    return {"key": key, "label": label, "format": "text", "before": before, "after": after}


def code_field(key: str, label: str, before: str, after: str) -> dict:
    """A before / after field drawn in monospace."""
    return {"key": key, "label": label, "format": "code", "before": before, "after": after}


def diff_field(key: str, label: str, before: str, after: str) -> dict:
    """A field drawn as a unified diff. Falls back to ``code`` when no diff can be built (too large or
    identical): the user still sees both values."""
    lines = line_diff(before, after) if before != after else None
    if lines is None:
        return code_field(key, label, before, after)
    masked = redact_diff("\n".join(lines))
    return {"key": key, "label": label, "format": "diff", "before": before, "after": after, **diff_display(masked)}
