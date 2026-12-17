"""Pairing records shared by a classic CLI session and one editor (ACP) window on this host.

The handshake is opt-in and never automatic: ``/ide`` in the terminal writes an *offer* for the
current CLI session with a one-time code; ``/ide`` in an editor chat whose folder and profile match
shows the same code and pairs only after the user confirms it there. A pairing binds exactly one
editor identity (a per-window token plus that window's ACP session id), so text and selections from
any other window are refused. Either side's ``/ide`` (or the terminal exiting) revokes it; revoking
deletes only these records, never the CLI conversation.

Everything lives under ``<HERMES_HOME>/ide_pairing/`` (directory 0700, files 0600): the trust
boundary is the OS user account, as for every local-IPC surface (SECURITY.md §2.6). The code is a
consent and identity check (the user sees which terminal they attach), not an authentication layer
on top of that boundary. A different profile has a different home, so it never sees the offer, and
each record also names the home it was made in.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from hermes_constants import get_hermes_home
from utils.files import atomic_json_write, atomic_write_text

OFFER_TTL_SECONDS = 600
_MAX_CONTEXT_ITEMS = 32


class PairingRefused(Exception):
    """A pairing step that did not happen; ``str()`` is the user-facing reason."""


@dataclass(frozen=True)
class Pairing:
    session_id: str
    cwd: str
    home: str
    code: str
    created_at: float
    expires_at: float
    editor_id: str | None = None

    @property
    def paired(self) -> bool:
        return self.editor_id is not None


def _dir() -> Path:
    return get_hermes_home() / "ide_pairing"


def _root() -> Path:
    """The records directory, created on first write (nothing exists until someone runs ``/ide``)."""
    root = _dir()
    root.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        os.chmod(root, 0o700)
    return root


def _key(session_id: str) -> str:
    if not session_id or not all(c.isalnum() or c in "-_" for c in session_id):
        raise PairingRefused("This session has no id that can be paired.")
    return session_id


def _record_path(session_id: str) -> Path:
    return _dir() / f"{_key(session_id)}.json"


def _same_dir(a: str, b: str) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def _home() -> str:
    return str(get_hermes_home())


def _read(path: Path) -> Pairing | None:
    try:
        return Pairing(**json.loads(path.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, TypeError):
        return None


def _write(pairing: Pairing) -> None:
    _root()
    atomic_json_write(_record_path(pairing.session_id), asdict(pairing), mode=0o600)


def offer(session_id: str, cwd: str) -> Pairing:
    """A fresh offer (any earlier offer or pairing for this session is revoked first)."""
    revoke(session_id)
    now = time.time()
    pairing = Pairing(session_id=session_id, cwd=os.path.realpath(cwd), home=_home(),
                      code=f"{secrets.randbelow(10**6):06d}", created_at=now, expires_at=now + OFFER_TTL_SECONDS)
    _write(pairing)
    return pairing


def status(session_id: str) -> Pairing | None:
    """This session's live record: a pairing, or an unexpired offer."""
    pairing = _read(_record_path(session_id))
    if pairing is None or pairing.home != _home():
        return None
    if not pairing.paired and pairing.expires_at < time.time():
        revoke(session_id)
        return None
    return pairing


def offers_for(cwd: str) -> list[Pairing]:
    """Unexpired, unpaired offers made in this profile for exactly *cwd* (newest first)."""
    found = []
    for path in _dir().glob("*.json"):
        pairing = _read(path)
        if pairing and not pairing.paired and pairing.home == _home() and _same_dir(pairing.cwd, cwd):
            if pairing.expires_at >= time.time():
                found.append(pairing)
    return sorted(found, key=lambda p: p.created_at, reverse=True)


def confirm(session_id: str, code: str, editor_id: str, cwd: str) -> Pairing:
    """Bind *editor_id* to the offer for *session_id* once; the code is single-use."""
    pairing = status(session_id)
    if pairing is None or pairing.paired:
        raise PairingRefused("That terminal is no longer waiting to pair. Run /ide in the terminal again.")
    if pairing.home != _home():
        raise PairingRefused("That terminal runs under a different Hermes profile.")
    if not _same_dir(pairing.cwd, cwd):
        raise PairingRefused("That terminal is in a different folder than this editor window.")
    if not secrets.compare_digest(pairing.code, code.strip()):
        raise PairingRefused("The code does not match the one shown in the terminal.")
    try:
        os.close(os.open(_root() / f"{_key(session_id)}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        raise PairingRefused("Another editor window already paired with that terminal.") from None
    paired = replace(pairing, editor_id=editor_id, code="")
    _write(paired)
    return paired


def paired_with(editor_id: str) -> Pairing | None:
    """The terminal session this editor identity is paired with, if any."""
    for path in _dir().glob("*.json"):
        pairing = _read(path)
        if pairing and pairing.paired and editor_id and pairing.home == _home() \
                and secrets.compare_digest(pairing.editor_id or "", editor_id):
            return pairing
    return None


def send(session_id: str, editor_id: str, text: str) -> None:
    """Queue *text* for the terminal's next turn; only the paired editor identity may."""
    pairing = status(session_id)
    if pairing is None or not pairing.paired or not editor_id or not secrets.compare_digest(pairing.editor_id or "", editor_id):
        raise PairingRefused("This editor window is not paired with that terminal.")
    inbox = _root() / f"{_key(session_id)}.inbox"
    inbox.mkdir(mode=0o700, exist_ok=True)
    if len(list(inbox.iterdir())) >= _MAX_CONTEXT_ITEMS:
        raise PairingRefused("The terminal has not picked up earlier editor context yet.")
    atomic_write_text(inbox / f"{time.time_ns():020d}-{secrets.token_hex(4)}.txt", text)


def take_context(session_id: str) -> list[str]:
    """Editor context queued for *session_id*, oldest first, removed as it is read (paired only)."""
    pairing = status(session_id) if session_id else None
    if pairing is None or not pairing.paired:
        return []
    inbox = _dir() / f"{_key(session_id)}.inbox"
    items = []
    for path in sorted(inbox.glob("*.txt")) if inbox.is_dir() else ():
        try:
            items.append(path.read_text(encoding="utf-8-sig"))
            path.unlink()
        except OSError:
            continue
    return items


def revoke(session_id: str) -> Pairing | None:
    """Delete this session's offer or pairing (and any undelivered editor context)."""
    try:
        path = _record_path(session_id)
    except PairingRefused:
        return None
    pairing = _read(path)
    for stale in (path, path.with_suffix(".claim")):
        stale.unlink(missing_ok=True)
    shutil.rmtree(path.with_suffix(".inbox"), ignore_errors=True)
    return pairing