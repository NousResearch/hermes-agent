"""The admission media rules the store applies when it releases settled admissions: the native references a payload holds and the retained documents a hosted prompt names; and the archive (spillover and prune-original) references a transcript row points at, which a delete records as retirement candidates.

``hosted_document_references`` takes the profile's retained media root as ``media_root``. Standard library only.
"""

from __future__ import annotations

import re
from pathlib import Path


_API_IMAGE_NAME = re.compile(r'api_[0-9a-f]{32}\.(png|jpg|gif|webp)')
_SHA256_NAME = re.compile(r'[0-9a-f]{64}')


# A hosted room's non-image document is retained under ``native-inputs/<sha256>/<name>`` like any
# other input, but rides in the committed prompt as a path line (``session_hosted_attachments``),
# not as a structured reference. Same literal the hosted payload builders append.
HOSTED_DOCUMENT_LINE = '\n[Shared attachment] file: '
_HOSTED_DOCUMENT_RE = re.compile(re.escape(HOSTED_DOCUMENT_LINE) + r'([^\n]+)\n')


def names_hosted_document(text, tail):
    """*text* (raw, or the JSON of structured content) names the file ending in *tail* on a hosted document line."""
    return re.search(re.escape(HOSTED_DOCUMENT_LINE.lstrip('\n')) + r'[^\n]*' + re.escape(tail), text) is not None


def hosted_document_references(request_id, payload, media_root):
    """Retained document references a hosted admission's prompt names (``[]`` for other rows).

    Only content-addressed names under this profile's retained root count, and never an API
    image name: those are held by ``api_turn_v1`` in every status, so a member's prompt text
    can name one without gaining deletion authority over it."""
    if not str(request_id).startswith('hosted:') or not isinstance(payload.get('text'), str):
        return []
    root = Path(media_root)
    references = []
    for value in _HOSTED_DOCUMENT_RE.findall(payload['text']):
        path = Path(value)
        if (path.is_absolute() and path.parent.parent == root and _SHA256_NAME.fullmatch(path.parent.name)
                and not _API_IMAGE_NAME.fullmatch(path.name)):
            references.append({'path': value, 'sha256': path.parent.name})
    return references


def admission_media_references(payload):
    """Native references eligible as deletion candidates after terminal settlement."""
    return list(payload.get('attachments_v1', {}).get('media', ())) + list(
        payload.get('native_text_v1', {}).get('media', ()))


# Every pointer form of a spill archive (host path, ``~``-relative, in-container mount) carries the
# ``spillover/<name>`` segment, with either separator (Windows paths are backslashed, JSON-escaped inside
# structured content); sandbox-fallback ``hermes-results/<name>`` pointers do not. Prune stubs always
# render ``cache/pruned/<name>`` (posix display path), so that segment is required.
SPILLOVER_SUBDIR = 'cache/spillover'
PRUNED_SUBDIR = 'cache/pruned'  # originals of tool results the proactive prune shortened
_ARCHIVE_NAME_RES = {
    SPILLOVER_SUBDIR: re.compile(r"spillover(?:/|\\+)([A-Za-z0-9_.-]+)"),
    PRUNED_SUBDIR: re.compile(r"cache/pruned/([A-Za-z0-9_.-]+)"),
}
# The substrings every row holding an archive pointer contains: the store's prefilter.
ARCHIVE_POINTER_MARKERS = ('spillover', 'cache/pruned/')


def archive_refs_in_text(*texts) -> set:
    """``"<subdir>/<name>"`` keys (``cache/spillover/x.txt``, ``cache/pruned/y.json``) of every archive
    the transcript text points at (empty set on none)."""
    refs: set = set()
    for text in texts:
        if not isinstance(text, str):
            continue
        for subdir, pattern in _ARCHIVE_NAME_RES.items():
            refs.update(f"{subdir}/{name}" for name in pattern.findall(text))
    return refs


def retirement_candidates_in_text(*texts) -> set:
    """The retirement-candidate values of the archives *texts* point at: a spillover archive by its
    basename (the form every store recorded before prune originals), a prune original by its
    ``cache/pruned/<name>`` reference."""
    spill = SPILLOVER_SUBDIR + "/"
    return {ref.removeprefix(spill) for ref in archive_refs_in_text(*texts)}


def spillover_names_in_text(*texts) -> set:
    """Spillover archive basenames referenced by transcript message text (empty set on none)."""
    prefix = SPILLOVER_SUBDIR + "/"
    return {ref[len(prefix):] for ref in archive_refs_in_text(*texts) if ref.startswith(prefix)}
