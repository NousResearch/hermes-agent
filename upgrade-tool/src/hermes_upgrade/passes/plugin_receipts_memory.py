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
    escapes the reader and the lookup), "unsupported" (a special sidecar, or a link to one), or "ok".
    Only "absent" and "ok" are silent; the others are kept as they are and reported (home-layout.md
    plugins-nest-catalog-record: a malformed sidecar is reported, not converted)."""

    kind: str
    metadata: dict[str, Any] | None = None
    link: bool = False
    detail: str = ""


# Copied from hermes-agent v0.21.6 hermes_cli/plugins_cmd_git.py:37-48; changes: overlay read, returns a
# decision instead of raising (identical through v1.0.2 hermes_cli/plugins_cmd_git.py:38-49). Entry kinds
# are probed without following the leaf first: a FIFO (or a link to one) is never opened, since reading
# it would block; `View.exists` only answers for regular files and directories.
def read_sidecar(home: HomeView) -> Sidecar:
    info = home.info(KEY, follow_symlinks=False)
    if info is None:
        return Sidecar("absent")
    link = info.kind == "symlink"
    if link:
        info = home.info(KEY)
        if info is None:  # dangling: `path.exists()` is False, nothing to read
            return Sidecar("absent")
    if info.kind not in ("file", "dir"):
        return Sidecar("unsupported", detail="not a regular file")
    if info.kind == "dir":  # read_text raises IsADirectoryError (OSError): PluginOperationError
        return Sidecar("unreadable", detail="a directory, not a file")
    try:
        raw = home.read_bytes(KEY)
    except OSError:
        return Sidecar("unreadable", detail="cannot be read")
    try:
        # Path.read_text(encoding="utf-8-sig"): BOM dropped, strict, universal newlines.
        text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        return Sidecar("undecodable")
    # Any parser rejection is damage to this one sidecar (owner rule 3A, SK07): skipped and reported,
    # never a pair rollback. Beyond JSONDecodeError the parser raises a plain ValueError for an
    # integer over the interpreter's digit limit and RecursionError for deep nesting.
    try:
        value = json.loads(text)
    except ValueError, RecursionError:
        return Sidecar("unreadable", detail="not valid JSON")
    if not isinstance(value, dict):
        return Sidecar("unreadable", detail="not a JSON object")
    return Sidecar("ok", value, link=link)


# Original: which record keys a lookup reaches. v1.0.2 hermes_cli/plugins_cmd.py:756-758 looks up every
# metadata key whose `_plugins_dir() / key` is a directory; listing, update and install paths pass
# directories directly under the plugins root (catalogue: 'an installed/discovered plugin directly under
# the home plugins root'). `_install_record` (v0.21.6 hermes_cli/plugins_cmd_catalog.py:91-102) then
# requires `plugin_dir.parent == _plugins_dir()` and looks up `plugin_dir.name`.
# None: a legal native name the engine's portable path policy cannot address (a POSIX backslash, a
# drive-like colon, a reserved name): an entry of that name exists, so the release may reach the record,
# but the tool cannot tell whether it is a directory. Such a record is kept and reported, never
# converted through direct I/O; a key without such an entry is simply unreachable.
def reachable(home: HomeView, key: str, *, windows: bool = False) -> bool | None:
    if not key or key in (".", "..") or "/" in key or (windows and "\\" in key) or "\0" in key:
        return False
    path = PurePosixPath(PLUGINS, key)
    if path.parent != PurePosixPath(PLUGINS):
        return False
    try:
        return home.is_dir(path.as_posix())
    except ValueError:
        pass
    try:
        listed = home.is_dir(PLUGINS) and path.as_posix() in set(home.iterdir(PLUGINS))
    except OSError, ValueError:
        return None
    return None if listed else False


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


# Original: (records to nest, flat records an unaddressable entry may reach; kept and reported).
def owed_keys(home: HomeView, metadata: dict[str, Any], *, windows: bool = False) -> tuple[list[str], int]:
    keys, uncertain = [], 0
    for key, record in metadata.items():
        if migrated(record) is None:
            continue
        verdict = reachable(home, key, windows=windows)
        if verdict:
            keys.append(key)
        elif verdict is None:
            uncertain += 1
    return keys, uncertain
