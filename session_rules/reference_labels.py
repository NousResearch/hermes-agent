"""Short labels for the file references (``@file:`/long/path/report.pdf```) a chat opens with.

Display only: the stored message and what the model reads keep the full reference.
Desktop twin: ``apps/desktop/src/components/assistant-ui/reference-kinds.ts::labelWithoutLeadingRefs``.
"""

from __future__ import annotations

import re

# The start of a leading reference, so a storage read can ask for more text only when it needs to skip one.
PATH_REFERENCE_STARTS = ("@file:", "@folder:", "@image:", "@line:")

# A quoted value may lose its closing quote to an excerpt cut: then it runs to the end of the text.
_LEADING_REFERENCE = re.compile(
    r"\s*(?:" + "|".join(PATH_REFERENCE_STARTS) + r")"
    r"(?:(?P<quote>[`\"'])(?P<quoted>.+?)(?:(?P=quote)(?::\d+(?:-\d+)?)?[,.;!?]*|\Z)|(?P<bare>\S+))")
# Webapp uploads are staged as ``web-<16 hex>-<name>``.
_STAGED_UPLOAD = re.compile(r"[\\/](?:attachments|uploads)[\\/]web-[0-9a-f]{16}-([^\\/]+)$")
# What reference expansion appends below the typed text.
_EXPANSION_FOOTER = re.compile(r"(?:^|\s\s)--- (?:Attached Context|Context Warnings) ---")


def reference_file_name(path: str) -> str:
    """The last part of a POSIX or Windows path, without the staging prefix of an upload."""
    trimmed = path.rstrip("\\/")
    staged = _STAGED_UPLOAD.search(trimmed)
    return staged.group(1) if staged else re.split(r"[\\/]", trimmed)[-1] or path


def label_without_leading_references(text: str) -> str:
    """*text* without the file references it opens with; their file names when nothing else was typed."""
    names: list[str] = []
    end = 0
    while found := _LEADING_REFERENCE.match(text, end):
        names.append(reference_file_name(found["quoted"] or found["bare"].rstrip(",.;!?")))
        end = found.end()
    if not names:
        return text
    typed = _EXPANSION_FOOTER.split(text[end:].lstrip(), maxsplit=1)[0].rstrip()
    return typed if re.search(r"\w", typed) else ", ".join(names)
