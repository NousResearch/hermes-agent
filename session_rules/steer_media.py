"""The note a steered image travels in, and the same row as a transcript shows it.

A mid-turn steer reaches the model as text (``prompt_builder.steer_user_row``), so an image rides it as a
note naming its saved path. Builder and reader live together: a reworded note must stay readable."""

import re

_NOTE = (
    "[The user attached an image with this message. It is saved at: {path}. Its content is not "
    "inlined here: look at it yourself with vision_analyze using image_url: {path} instead of asking "
    "the user to describe it.]")
# Anywhere in the text: several steers taken together are joined into one row.
_NOTE_RE = re.compile(
    r"^\[The user attached an image with this message\. It is saved at: (?P<path>[^\n]+?)\. Its content is not "
    r"inlined here: look at it yourself with vision_analyze using image_url: (?P=path) instead of asking "
    r"the user to describe it\.\]\n{0,2}", re.MULTILINE)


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
