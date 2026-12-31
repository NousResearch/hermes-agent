"""Masks in the text a patch looks for.

File reads and command output show a mask where the redactor hid a value. An agent that copies such a
line sends the mask as part of the text to find. The precise matching strategies cannot place it, but a
similarity match accepts the real line and the replacement then writes the mask over the hidden value.
"""

import logging
import re
import shlex
from collections import Counter
from itertools import zip_longest
from typing import NamedTuple, Optional

logger = logging.getLogger(__name__)

HIDDEN_VALUE_PREFIX = "The text to find contains "

# What agent/redact*.py emit: ``***``, ``«redacted:…»`` / ``«redacted-secret»``, ``[REDACTED PRIVATE KEY]``
# and ``9f8e7d...b1a0``. Ordinary text has these shapes too (``main...feature``, ``***Important***``), so a
# match only says that the file's masked view is worth computing.
_MASK_RE = re.compile(r"""\*{3,}|«redacted[^»\n]*»|\[REDACTED[^\]\n]*\]|[^\s"'`]{4,6}\.{3}[^\s"'`]{4}""")
_KEY_MASK = "[REDACTED PRIVATE KEY]"
_VALUE_MASK = "«redacted:"
_KEY_END_RE = re.compile(r"-----END[A-Z ]*PRIVATE KEY")


def _masks(text: str) -> "Counter[str]":
    # A longer run of stars is a banner, or a mask that touches another star: one mark either way.
    return Counter("***" if mask.startswith("***") else mask for mask in _MASK_RE.findall(text))


def _plain(line: str) -> str:
    return "".join(line.split()).casefold()


class _HiddenLine(NamedTuple):
    first: int  # raw lines first..last are shown as the one line ``shown``
    last: int
    shown: str
    raw: str
    masks: "Counter[str]"


def _hidden_lines(content: str, view: str) -> list[_HiddenLine]:
    """The lines of ``view`` that hold a mask the same place of ``content`` does not."""
    raw, shown = content.split("\n"), view.split("\n")
    hidden, i = [], 0
    for j, line in enumerate(shown):
        if i < len(raw) and raw[i] == line:
            i += 1
            continue
        end = i + 1
        if len(raw) != len(shown):  # one line can stand for several
            if _KEY_MASK in line:
                end = _key_block_end(raw, i, shown[j + 1:j + 3])
            elif _VALUE_MASK in line:  # a configured secret, which can hold line breaks
                end = _next_place(raw, i, shown[j + 1:j + 3]) or end
        actual = "\n".join(raw[i:end])
        if masks := _masks(line) - _masks(actual):
            hidden.append(_HiddenLine(i, end - 1, line, actual, masks))
        i = end
    if i != len(raw):
        raise ValueError("the masked view does not line up with the file")
    return hidden


def _key_block_end(raw: list[str], start: int, following: list[str]) -> int:
    """Where the private key at ``start`` ends: at its END line, else where the lines shown after it begin."""
    if start < len(raw) and "-----BEGIN" in raw[start]:
        for k in range(start, len(raw)):
            if _KEY_END_RE.search(raw[k]):
                return k + 1
    return _next_place(raw, start, following) or len(raw) + 1


def _next_place(raw: list[str], start: int, following: list[str]) -> Optional[int]:
    return next((k for k in range(start + 1, len(raw) + 1) if raw[k:k + 2] == following), None)


def _find_hidden(lines: list[str], content: str, view: str, spans: Optional[list[tuple[int, int]]]) -> Optional[str]:
    hidden = _hidden_lines(content, view)
    if spans is None:
        # The agent can copy part of a line, or retype it with other spacing or capitals, so a line of its text
        # only has to read like a part of the shown one.
        places = [(_plain(at.shown), _plain(at.raw), at.masks) for at in hidden]
        return next((mask for line in lines if (masks := _masks(line)) for shown, raw, hides in places
                     if _plain(line) in shown and _plain(line) not in raw for mask in masks if mask in hides), None)
    for start, end in spans:
        first = content.count("\n", 0, start)
        region = content[start:end].split("\n")
        here = [at.masks for at in hidden if at.first < first + len(region) and at.last >= first]
        for shown, actual in zip_longest(lines, region, fillvalue=""):
            for mask in _masks(shown) - _masks(actual):
                if any(mask in masks for masks in here):
                    return mask
    return None


def hidden_value_error(search: str, content: str, path: str = "", *,
                       spans: Optional[list[tuple[int, int]]] = None) -> Optional[str]:
    """Error text when a mask in ``search`` stands for a value hidden in ``content``, else None. It does where
    read_file or ``cat`` shows the mask for ``path`` and the same line of the text does not hold it.
    ``spans``: the parts of ``content`` matched line for line; only their lines count."""
    lines = [line.strip() for line in search.split("\n")]
    if not any(_MASK_RE.search(line) and (spans or line not in content) for line in lines):
        return None
    try:
        from agent.redact import _is_secret_file_arg, redact_sensitive_text, redact_terminal_output  # health: allow PLC0415 -- agent.redact reads security.redact_secrets when first imported
        views = (lambda: redact_sensitive_text(content, file_read=True, secret_file=_is_secret_file_arg(path)),
                 lambda: redact_terminal_output(content, f"cat {shlex.quote(path)}"))
        hidden = next((mask for show in views if (mask := _find_hidden(lines, content, show(), spans))), None)
    except Exception:  # nobody can tell what the mask stands for: refusing loses nothing, a false success does
        logger.exception("patch: could not compare the masked view with the file")
        hidden = next(iter(_masks(search)))
    if hidden is None:
        return None
    return (f"{HIDDEN_VALUE_PREFIX}{hidden}, a mask shown in place of a hidden value; the file does not "
            "hold that text there. Nothing was changed. Patch a smaller part that leaves the hidden value out.")
