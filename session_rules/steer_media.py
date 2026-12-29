"""The note a steered image travels in, and the same row as a transcript shows it.

A mid-turn steer reaches the model as text (``prompt_builder.steer_user_row``), so an image rides it as a
note naming its saved path. Builder and reader live together: a reworded note must stay readable.

What tells such a row from words that merely quote a note is the steer's submission id, minted here and stored
in the row's ``display_metadata`` whether the running turn took the steer or it became the next prompt."""

import re
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

_ID_PREFIX = "steer-image-"
_NOTE = (
    "[The user attached an image with this message. It is saved at: {path}. Its content is not "
    "inlined here: look at it yourself with vision_analyze using image_url: {path} instead of asking "
    "the user to describe it.]")
# Anywhere in the text: several steers taken together are joined into one row.
_NOTE_RE = re.compile(
    r"^\[The user attached an image with this message\. It is saved at: (?P<path>[^\n]+?)\. Its content is not "
    r"inlined here: look at it yourself with vision_analyze using image_url: (?P=path) instead of asking "
    r"the user to describe it\.\]\n{0,2}", re.MULTILINE)


def steer_submission_id(*, images: bool) -> str:
    """The id an accepted steer is acknowledged with and stored under; it says whether images came with it."""
    return (_ID_PREFIX if images else "") + uuid4().hex


def carries_steered_image(message: Any) -> bool:
    """Whether *message* holds a steer that was accepted with images."""
    metadata = message.get("display_metadata") if isinstance(message, Mapping) else None
    if not isinstance(metadata, Mapping):
        return False
    more = metadata.get("submission_ids")
    return any(isinstance(held, str) and held.startswith(_ID_PREFIX)
               for held in (metadata.get("submission_id"), *(more if isinstance(more, list) else ())))


def steer_image_note(path: str) -> str:
    return _NOTE.format(path=path)


def _quoted(path: str) -> str:
    """Quoted so a reader takes a path with spaces whole (``agent.context_references`` reads it back)."""
    quote = next((mark for mark in "`\"'" if mark not in path), "")
    return f"{quote}{path}{quote}"


def show_steer_images(text: str) -> str:
    """*text* with each image note as an ``@image:`` line below the words: the form an ordinary turn's
    images are stored in, which every transcript already draws."""
    paths = [match["path"] for match in _NOTE_RE.finditer(text)]
    if not paths:
        return text
    refs = "\n".join(f"@image:{_quoted(path)}" for path in paths)
    return "\n".join(part for part in (_NOTE_RE.sub("", text).strip(), refs) if part)
