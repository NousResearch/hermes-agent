"""Publish a preview to a host for an explicit audience, then update or withdraw it.

The Desktop preview's Publish menu drives this module through ``hermes_cli/web_routers/publications.py``.
It owns the rules every host gets for free:

* Only audiences the host enforces are offered (:meth:`PublishHost.audiences`). Asking a host for
  any other audience is refused before anything is uploaded; there is no fallback to ``public``.
* With no host installed (or none enforcing the audience) the only option is the private preview
  that already exists on this computer.
* Every release is checked against the host's own status readback. A target that reports another
  audience than the one requested is withdrawn at once and the release fails.
* A failed release leaves the previous record, link and revision untouched.
* Withdrawal believes only the host's readback (``absent``); a host that still serves the target
  keeps the record live. The local source is never touched.

One record per (session, source) lives in ``<profile home>/publications.json``: host, target id,
link, audience, viewers, deployed content hash and revision. Comparing that hash with the source's
current hash is what shows Draft (changed since release) versus Live.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

from agent.publish_host import ABSENT, AUDIENCES, LIVE, PublishHost

_STORE_NAME = "publications.json"
_HASH_MAX_FILES = 5000
_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__", ".ample"})
_lock = threading.Lock()


class PublicationError(ValueError):
    """A refused or failed publication step; the message is shown to the user."""


def _home() -> Path:
    from hermes_constants import get_hermes_home

    return get_hermes_home()


def _store_path() -> Path:
    return _home() / _STORE_NAME


def _key(session_id: str, source: Path) -> str:
    return f"{session_id or ''}\n{source}"


def _load() -> dict[str, Any]:
    try:
        data = json.loads(_store_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(data: dict[str, Any]) -> None:
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".publications-", dir=str(path.parent))
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _refuse_protected(source: Path) -> None:
    """Never upload a home directory, the Hermes home, or a folder holding either."""
    resolved = source.resolve()
    for protected in (Path.home().resolve(), _home().resolve()):
        if protected.is_relative_to(resolved):
            raise PublicationError(f"{source} is or holds a home folder; move the app into its own folder to publish it.")
    if resolved.parent == resolved:
        raise PublicationError("A filesystem root cannot be published.")


def _files(source: Path) -> list[Path]:
    _refuse_protected(source)
    if source.is_file():
        return [source]
    found: list[Path] = []
    for root, dirs, names in os.walk(source):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for name in sorted(names):
            found.append(Path(root) / name)
            if len(found) > _HASH_MAX_FILES:
                raise PublicationError(f"{source} holds more than {_HASH_MAX_FILES} files; publish a smaller folder.")
    return found


def content_hash(source: Path) -> str:
    """SHA-256 over every uploaded file's relative path and bytes: the identity of one release."""
    digest = hashlib.sha256()
    base = source if source.is_dir() else source.parent
    for path in _files(source):
        digest.update(str(path.relative_to(base)).encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _upload_summary(source: Path) -> dict[str, Any]:
    files = _files(source)
    return {"path": str(source), "files": len(files), "bytes": sum(p.stat().st_size for p in files)}


def _hosts() -> list[PublishHost]:
    from agent.publish_host_registry import list_hosts

    return list_hosts()


def _host(name: str) -> PublishHost:
    from agent.publish_host_registry import get_host

    host = get_host(name)
    if host is None:
        raise PublicationError(f"No installed publish host is called '{name}'. Nothing was uploaded.")
    return host


def _enforced(host: PublishHost) -> list[str]:
    try:
        declared = host.audiences()
    except Exception:  # health: allow BLE001 -- a broken host offers nothing rather than a guess
        return []
    return [a for a in AUDIENCES if a in (declared or [])]


def _describe(host: PublishHost) -> dict[str, Any]:
    try:
        disclosure = dict(host.disclosure() or {})
    except Exception:  # health: allow BLE001 -- shown as unknown, the host is still listed
        disclosure = {}
    return {
        "name": host.name,
        "display_name": host.display_name,
        "audiences": _enforced(host),
        "host": str(disclosure.get("host") or ""),
        "uploads": str(disclosure.get("uploads") or ""),
    }


def view(session_id: str, source: Path) -> dict[str, Any]:
    """Everything the Publish menu shows: hosts with their enforced audiences, this preview's record,
    what would be uploaded and whether the source changed since the live release."""
    record = _load().get(_key(session_id, source))
    draft = content_hash(source)
    live = bool(record and record.get("state") == LIVE)
    return {
        "hosts": [_describe(h) for h in _hosts()],
        "audiences": list(AUDIENCES),
        "upload": _upload_summary(source),
        "record": record,
        "draft_hash": draft,
        "changed": bool(live and record.get("deployed_hash") != draft),
    }


def _same_viewers(a: list[str], b: Any) -> bool:
    return sorted(v.lower() for v in a) == sorted(str(v).lower() for v in (b or []))


def _readback(host: PublishHost, target_id: str) -> dict[str, Any]:
    try:
        status = dict(host.status(target_id) or {})
    except Exception as exc:  # health: allow BLE001 -- an unreadable host is reported, never assumed
        raise PublicationError(f"{host.display_name} did not report the target's status: {exc}") from exc
    return status


def publish(session_id: str, source: Path, *, host_name: str, audience: str,
            viewers: Optional[list[str]] = None) -> dict[str, Any]:
    """Release ``source`` to ``host_name`` for ``audience``; a live record for that host releases to the
    same target (same link). Returns the stored record."""
    host = _host(host_name)
    viewers = [v.strip() for v in (viewers or []) if v and v.strip()]
    if audience not in AUDIENCES:
        raise PublicationError(f"Unknown audience '{audience}'.")
    if audience not in _enforced(host):
        raise PublicationError(
            f"{host.display_name} cannot restrict a site to '{audience}'. Nothing was uploaded; "
            "choose an audience it enforces or keep the private preview.")
    if audience == "named_people" and not viewers:
        raise PublicationError("Name at least one viewer for a site shared with named people.")
    if audience != "named_people":
        viewers = []
    key = _key(session_id, source)
    with _lock:
        previous = _load().get(key)
    target_id = None
    if previous and previous.get("state") == LIVE and previous.get("host") == host.name:
        target_id = previous.get("target_id")
    released_hash = content_hash(source)
    try:
        receipt = dict(host.publish(source=str(source), audience=audience, viewers=viewers, target_id=target_id) or {})
    except Exception as exc:  # health: allow BLE001 -- the old release stays; the failure is recorded on it
        _note_failure(key, previous, f"{host.display_name} did not release it: {exc}")
        raise PublicationError(f"{host.display_name} did not release it: {exc}. The previous link is unchanged.") from exc
    new_target = str(receipt.get("target_id") or "")
    if not new_target or (target_id and new_target != target_id):
        _note_failure(key, previous, "the host's receipt named no target or another target")
        raise PublicationError(f"{host.display_name} returned an unusable receipt. The previous link is unchanged.")
    status = _readback(host, new_target)
    if status.get("state") != LIVE or status.get("audience") != audience or (
            audience == "named_people" and not _same_viewers(viewers, status.get("viewers"))):
        try:  # never leave a new, wider-than-asked site up
            if not target_id:
                host.withdraw(new_target)
        finally:
            _note_failure(key, previous, f"readback reported audience '{status.get('audience')}'")
        raise PublicationError(
            f"{host.display_name} reported a different audience than '{audience}' after the release, "
            "so it was not accepted." + ("" if target_id else " The new site was withdrawn."))
    record = {
        "host": host.name, "host_display": host.display_name, "target_id": new_target,
        "url": str(status.get("url") or receipt.get("url") or ""), "audience": audience, "viewers": viewers,
        "revision": str(status.get("revision") or receipt.get("revision") or ""),
        "deployed_hash": released_hash, "state": LIVE, "source": str(source),
        "published_at": (previous or {}).get("published_at") if target_id else time.time(),
        "released_at": time.time(), "last_error": "",
    }
    with _lock:
        data = _load()
        data[key] = record
        _save(data)
    return record


def _note_failure(key: str, previous: Optional[dict[str, Any]], message: str) -> None:
    if not previous:
        return
    with _lock:
        data = _load()
        if key in data:
            data[key] = {**data[key], "last_error": message}
            _save(data)


def _record(session_id: str, source: Path) -> tuple[str, dict[str, Any], PublishHost]:
    key = _key(session_id, source)
    record = _load().get(key)
    if not record:
        raise PublicationError("This preview has not been published.")
    return key, record, _host(str(record.get("host")))


def refresh(session_id: str, source: Path) -> dict[str, Any]:
    """Read the host's status back into the record (a site removed on the host reads as withdrawn)."""
    key, record, host = _record(session_id, source)
    status = _readback(host, str(record["target_id"]))
    updated = {**record, "state": LIVE if status.get("state") == LIVE else ABSENT,
               "revision": str(status.get("revision") or record.get("revision") or ""),
               "remote_audience": status.get("audience"), "checked_at": time.time()}
    with _lock:
        data = _load()
        data[key] = updated
        _save(data)
    return updated


def withdraw(session_id: str, source: Path) -> dict[str, Any]:
    """Withdraw the release; believed only when the host's readback says the target is gone."""
    key, record, host = _record(session_id, source)
    if record.get("state") != LIVE:
        raise PublicationError("This preview is not live.")
    target = str(record["target_id"])
    try:
        host.withdraw(target)
    except Exception as exc:  # health: allow BLE001 -- shown to the user, record kept live
        raise PublicationError(f"{host.display_name} did not withdraw it: {exc}. It is still live.") from exc
    status = _readback(host, target)
    if status.get("state") != ABSENT:
        raise PublicationError(f"{host.display_name} still serves {record.get('url')}. It is still marked live.")
    updated = {**record, "state": ABSENT, "withdrawn_at": time.time(), "last_error": ""}
    with _lock:
        data = _load()
        data[key] = updated
        _save(data)
    return updated
