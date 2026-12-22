"""Compression lock holders in this process that are proven safe for a concurrent append.

A turn may start while another attempt still holds the session's compression lock only when the
attempt cannot lose that turn's rows. An in-place attempt with a captured lease watermark is the one
such case: its commit archives up to the watermark and keeps every later row live. A rotating attempt
reads its tail ceiling before the parent flush, so a row appended after that read never reaches
the child. An attempt whose watermark capture failed archives everything. A holder from another
process cannot be identified at all. Each attempt attests here itself, after it captures the watermark
for its own fixed mode, and withdraws when it releases the lock. Configuration is never read.
"""

from __future__ import annotations

_IN_PLACE_FENCED: set[str] = set()


def attest_in_place_fenced(holder: str) -> None:
    """``holder`` is a watermark-fenced in-place attempt until :func:`withdraw` is called."""
    _IN_PLACE_FENCED.add(holder)


def withdraw(holder: str) -> None:
    _IN_PLACE_FENCED.discard(holder)


def is_in_place_fenced(holder: object) -> bool:
    """True only for a live attestation of this exact holder string."""
    return isinstance(holder, str) and holder in _IN_PLACE_FENCED
