"""Which files a reply may attach by naming their path in plain text (no ``MEDIA:`` tag)."""

import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Optional

# Folders of a Hermes home that hold what an agent made for the user. Everything else in a home is Hermes' own
# state (prompt snapshots, skills, memories, logs, plans): a reply that cites such a file is not asking to send it.
_OUTPUT_DIRS = frozenset({
    "image_cache", "audio_cache", "video_cache", "document_cache", "browser_screenshots",
    "workspace", "home", "sandboxes", "downloads", "wikis", "profile-exports", "session-exports",
})

# Folders under cache/ that hold saved tool output, downloaded packages and models, and Hermes' own state. The others
# stay output folders, since skills write what they make to folders of their own there.
_OWN_CACHE_DIRS = frozenset({
    "attachment-names", "blocked-scripts", "browser", "citations", "computer_use", "connectors", "delegation", "exec",
    "gateway-skills", "library_items", "mcp-npx", "partials", "piper-voices", "plugin-pending-delete",
    "plugin-update-locks", "plugin_host", "pnpm", "project_skill_scans", "pruned", "spillover", "terminal-output",
    "uv", "video", "vision", "wakewords", "web", "whisper.cpp",
})

# How a withheld path is logged, by its delivery verdict: a refused credential deserves a warning, a reply that
# cites a Hermes file is ordinary.
WITHHELD_LOG = {False: (logging.WARNING, "Not attaching credential path named in reply: %s"),
                None: (logging.INFO, "Not attaching Hermes-own path named in reply: %s")}


def bare_path_withheld(verdict: Optional[bool], named: str, resolved: Path, homes: Iterable[Path],
                       output_dirs: Iterable[str] = ()) -> bool:
    """Whether a bare path stays text. *verdict* is the delivery verdict for *resolved*: False (credential or
    system path) is always withheld, True (a cache or operator-allowed root) never, None only for a Hermes
    home's own file. The path as *named* counts too: skills and memories may be links to a folder elsewhere.
    *output_dirs* are further output folders, such as the workspace of the kanban task that names the path."""
    if verdict is not None:
        return not verdict
    roots = _spellings(homes)
    outputs = _spellings(map(Path, output_dirs), expand=True)
    if _in_further_output(resolved, roots, outputs):
        return False
    written = Path(os.path.abspath(named))
    return _hermes_own_file(resolved, roots) or (
        _hermes_own_file(written, roots) and not _in_further_output(written, roots, outputs))


def _spellings(folders: Iterable[Path], *, expand: bool = False) -> set[Path]:
    """Each folder as written and with its links followed. One that cannot be resolved must not stop the others:
    a card's workspace is free text and may name an unknown ``~user``."""
    found = set()
    for folder in folders:
        try:
            if expand:
                folder = folder.expanduser()
            found.add(Path(os.path.abspath(folder)))
            found.add(folder.resolve())
        except (OSError, RuntimeError, ValueError):
            continue
    return found


def _innermost_home(path: Path, homes: set[Path]) -> Optional[Path]:
    # A profile lies under the root's profiles/, which is no output folder: judge the file as the profile's.
    return max((home for home in homes if path.is_relative_to(home)), key=lambda home: len(home.parts), default=None)


def _in_further_output(path: Path, homes: set[Path], outputs: set[Path]) -> bool:
    """True in an output folder strictly below the file's own home: a folder that is or holds a whole home is none."""
    home = _innermost_home(path, homes)
    return home is not None and any(
        path.is_relative_to(folder) and folder != home and folder.is_relative_to(home) for folder in outputs)


def _hermes_own_file(path: Path, homes: set[Path]) -> bool:
    """True inside a Hermes home but outside the output folders of the innermost home that contains it."""
    home = _innermost_home(path, homes)
    return home is not None and not _in_output_folder(path.relative_to(home).parts)


def _in_output_folder(parts: tuple[str, ...]) -> bool:
    """Whether a file, given by its *parts* below a Hermes home, lies in one of that home's output folders."""
    folders, name = parts[:-1], parts[-1]
    if folders[:1] == ("sandboxes",) and folders[3:5] == ("home", ".hermes"):
        return _in_output_folder(parts[5:])  # sandboxes/<backend>/<task>/home/.hermes: the container's own Hermes home
    if folders[:1] == ("cache",):
        return len(folders) >= 2 and folders[1] not in _OWN_CACHE_DIRS  # never Hermes' own cache/*.json
    if folders[:1] == ("wikis",) and name.startswith("."):
        return False  # the code-wiki skill's state file, next to the pages
    return bool(
        (folders and folders[0] in _OUTPUT_DIRS)
        or folders[:2] == ("kanban", "workspaces")
        or (folders[:2] == ("kanban", "boards") and folders[3:4] == ("workspaces",))
    )
