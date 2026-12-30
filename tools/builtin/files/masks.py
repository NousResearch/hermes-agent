"""Masks in the text a patch looks for.

File reads and command output show a mask where the redactor hid a value. An agent that copies such a
line sends the mask as part of the text to find. The precise matching strategies cannot place it, but a
similarity match accepts the real line and the replacement then writes the mask over the hidden value.
"""

import logging
import re
import shlex
from collections import Counter
from typing import Optional

logger = logging.getLogger(__name__)

HIDDEN_VALUE_PREFIX = "The text to find contains "

# What agent/redact*.py emit: ``***``, ``«redacted:…»`` / ``«redacted-secret»``, ``[REDACTED PRIVATE KEY]``
# and ``9f8e7d...b1a0``. Ordinary text has these shapes too (``main...feature``, ``***Important***``), so a
# match only says that the file's masked view is worth computing.
_MASK_RE = re.compile(r"""\*{3,}|«redacted[^»\n]*»|\[REDACTED[^\]\n]*\]|[^\s"'`]{4,6}\.{3}[^\s"'`]{4}""")


def _masks(text: str) -> "Counter[str]":
    # A longer run of stars is a banner, or a mask that touches another star: one mark either way.
    return Counter("***" if mask.startswith("***") else mask for mask in _MASK_RE.findall(text))


def hidden_value_error(search: str, content: str, path: str = "", *,
                       regions: Optional[list[str]] = None) -> Optional[str]:
    """Error text when a mask in ``search`` stands for a value hidden in ``content``, else None: the text itself
    does not hold the mask there, and read_file or ``cat`` shows it for ``path``. ``regions``: the parts of
    ``content`` matched line for line, where a mask on another line proves nothing."""
    if not _MASK_RE.search(search):
        return None
    lines = search.split("\n")
    if regions is None:
        absent = [mask for line in lines for mask in _masks(line) if line.strip() not in content]
    else:
        absent = [mask for region in regions for shown, actual in zip(lines, region.split("\n"))
                  for mask in _masks(shown) - _masks(actual)]
    if not absent:
        return None
    try:
        from agent.redact import _is_secret_file_arg, redact_sensitive_text, redact_terminal_output  # health: allow PLC0415 -- agent.redact reads security.redact_secrets when first imported
        views = (lambda: redact_sensitive_text(content, file_read=True, secret_file=_is_secret_file_arg(path)),
                 lambda: redact_terminal_output(content, f"cat {shlex.quote(path)}"))
        hidden = next((mask for show in views for view in [show()] for mask in absent
                       if view.count(mask) > content.count(mask)), None)
    except Exception:  # nobody can tell what the mask stands for: refusing loses nothing, a false success does
        logger.exception("patch: could not compute the masked view")
        hidden = absent[0]
    if hidden is None:
        return None
    return (f"{HIDDEN_VALUE_PREFIX}{hidden}, a mask shown in place of a hidden value; the file does not "
            "hold that text there. Nothing was changed. Patch a smaller part that leaves the hidden value out.")
