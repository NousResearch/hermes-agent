"""Shared state of plugin-receipts: one read of `plugins/.install-metadata.json`."""

import json
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.api import PassState

KEY = "plugins/.install-metadata.json"
PLUGINS = "plugins"


@dataclass(slots=True)
class Memory:
    pass


type State = PassState[Memory]


@dataclass(frozen=True, slots=True)
class Sidecar:
    """kind: "absent", "unreadable" (the reader raises PluginOperationError: OSError, invalid JSON or not
    an object; every lookup then answers None and converts nothing), "undecodable" (UnicodeDecodeError
    escapes the reader and the lookup), "unsupported" (a symlinked or special sidecar), or "ok"."""

    kind: str
    metadata: dict[str, Any] | None = None
    link: bool = False


# Copied from hermes-agent v0.21.6 hermes_cli/plugins_cmd_git.py:37-48; changes: overlay read, returns a
# decision instead of raising (identical through v1.0.2 hermes_cli/plugins_cmd_git.py:38-49).
def read_sidecar(home: HomeView) -> Sidecar:
    if not home.exists(KEY):  # also a dangling symlink: `path.exists()` is False, nothing to read
        return Sidecar("absent")
    info = home.info(KEY, follow_symlinks=False)
    if info is None or info.kind == "other":
        return Sidecar("unsupported")
    try:
        raw = home.read_bytes(KEY)
    except OSError:
        return Sidecar("unreadable")
    try:
        # Path.read_text(encoding="utf-8-sig"): BOM dropped, strict, universal newlines.
        text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        return Sidecar("undecodable")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return Sidecar("unreadable")
    if not isinstance(value, dict):
        return Sidecar("unreadable")
    return Sidecar("ok", value, link=info.kind == "symlink")


# Original: which record keys a lookup reaches. v1.0.2 hermes_cli/plugins_cmd.py:756-758 looks up every
# metadata key whose `_plugins_dir() / key` is a directory; listing, update and install paths pass
# directories directly under the plugins root (catalogue: 'an installed/discovered plugin directly under
# the home plugins root'). `_install_record` (v0.21.6 hermes_cli/plugins_cmd_catalog.py:91-102) then
# requires `plugin_dir.parent == _plugins_dir()` and looks up `plugin_dir.name`.
def reachable(home: HomeView, key: str, *, windows: bool = False) -> bool:
    if not key or key in (".", "..") or "/" in key or (windows and "\\" in key) or "\0" in key:
        return False
    path = PurePosixPath(PLUGINS, key)
    return path.parent == PurePosixPath(PLUGINS) and home.is_dir(path.as_posix())


# Copied from hermes-agent v0.21.6 hermes_cli/plugins_cmd_catalog.py:150-169; changes: returns the
# migrated record of _write_catalog_block (:103-117) instead of writing it; same at v1.0.2 :175-195.
def migrated(record: object) -> dict[str, Any] | None:
    if not isinstance(record, dict):
        return None
    if isinstance(record.get("catalog"), dict):
        return None
    legacy_name = record.get("catalog_name")
    if not legacy_name:
        return None
    sha = str(record.get("revision") or "").lower()
    block = {
        "name": str(legacy_name),
        "repo": str(record.get("source") or "").split("#", 1)[0],
        "tier": str(record.get("catalog_tier") or "community"),
        "pin": sha,
        "sha": sha,
    }
    result = dict(record)
    result["catalog"] = block
    result.pop("catalog_name", None)
    result.pop("catalog_tier", None)
    return result


def owed_keys(home: HomeView, metadata: dict[str, Any], *, windows: bool = False) -> list[str]:
    return [
        key
        for key, record in metadata.items()
        if migrated(record) is not None and reachable(home, key, windows=windows)
    ]
