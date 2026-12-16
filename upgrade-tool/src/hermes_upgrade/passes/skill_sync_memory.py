"""Shared state of skill-sync: one inspection of the two sync-state paths of one home."""

import json
from dataclasses import dataclass
from typing import Any

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.api import PassState

DESTINATION = "skills/.sync_state"
LEGACY = "skills/.sync_manifest"


@dataclass(slots=True)
class Memory:
    pass


type State = PassState[Memory]


@dataclass(frozen=True, slots=True)
class Inspection:
    """What `read_sync_state` decides for this home.

    kind: "none" (the release converts nothing), "convert" (data is the object to write),
    "undecodable" (the release raises UnicodeDecodeError out of read_sync_state) or
    "unsupported" (a symlink at either path, or a legacy entry that is neither a regular file nor a
    directory: the release would follow the link or block reading a pipe; declared deviation).
    """

    kind: str
    data: dict[str, Any] | None = None


# Copied from hermes-agent v2026.8.3 tools/skills_sync_client.py:954-993; changes: reads through the
# overlay, returns the decision instead of writing; the v2026.9.7 refactor (tools/skills_sync_client.py:
# 259-281, identical at v2026.9.24) takes the same decisions: `path.exists()` wins even when the
# destination does not parse; only a legacy JSON object is carried; OSError and JSONDecodeError are
# swallowed (no conversion); a UnicodeDecodeError (a ValueError, not a JSONDecodeError) escapes.
def inspect(home: HomeView) -> Inspection:
    if home.exists(DESTINATION):
        return Inspection("none")
    destination = home.info(DESTINATION, follow_symlinks=False)
    if destination is not None:
        # A dangling symlink: v2026.8.3 replaces the link, v2026.9.7+ writes through it.
        return Inspection("unsupported")
    legacy = home.info(LEGACY, follow_symlinks=False)
    if legacy is None:
        return Inspection("none")
    if legacy.kind not in ("file", "dir"):
        return Inspection("unsupported")
    try:
        raw = home.read_bytes(LEGACY)
    except OSError:
        return Inspection("none")
    try:
        # Path.read_text(encoding="utf-8"): strict decoding, universal newlines.
        text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        return Inspection("undecodable")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return Inspection("none")
    if not isinstance(data, dict):
        return Inspection("none")
    return Inspection("convert", data)
