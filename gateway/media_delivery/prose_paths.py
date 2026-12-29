"""Which files a reply may attach by naming their path in plain text (no ``MEDIA:`` tag)."""

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Optional

# Folders of a Hermes home that hold what an agent made for the user. Everything else in a home is Hermes' own
# state (prompt snapshots, skills, memories, logs, plans): a reply that cites such a file is not asking to send it.
_OUTPUT_DIRS = frozenset({
    "image_cache", "audio_cache", "video_cache", "document_cache", "browser_screenshots",
    "workspace", "home", "sandboxes", "downloads",
})

# How a withheld path is logged, by its delivery verdict: a refused credential deserves a warning, a reply that
# cites a Hermes file is ordinary.
WITHHELD_LOG = {False: (logging.WARNING, "Not attaching credential path named in reply: %s"),
                None: (logging.INFO, "Not attaching Hermes-own path named in reply: %s")}


def bare_path_withheld(verdict: Optional[bool], resolved: Path, homes: Iterable[Path]) -> bool:
    """Whether a bare path stays text. *verdict* is the delivery verdict for *resolved*: False (credential or
    system path) is always withheld, True (a cache or operator-allowed root) never, None only for a Hermes
    home's own file."""
    return verdict is False or (verdict is None and _hermes_own_file(resolved, homes))


def _hermes_own_file(resolved: Path, homes: Iterable[Path]) -> bool:
    """True inside a Hermes home but outside the output folders of the innermost home that contains it."""
    relative = None
    for home in homes:
        try:
            parts = resolved.relative_to(home.resolve()).parts
        except (OSError, RuntimeError, ValueError):
            continue
        # A profile lies under the root's profiles/, which is no output folder: judge the file as the profile's.
        if relative is None or len(parts) < len(relative):
            relative = parts
    if relative is None:
        return False
    folders = relative[:-1]
    return not (
        (folders and folders[0] in _OUTPUT_DIRS)
        or (len(folders) >= 2 and folders[0] == "cache")  # cache/<folder>/..., never Hermes' own cache/*.json
        or folders[:2] == ("kanban", "workspaces")
        or (folders[:2] == ("kanban", "boards") and folders[3:4] == ("workspaces",))
    )
