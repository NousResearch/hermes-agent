"""``record-delivery``: save a delivered notice as a session of its own, in the gateway that serves the profile.

A notification channel that keeps a transcript per delivery sends a short preview and links the full text by
session id. A notice with no session behind it (a script-only cron job, a failure notice, ``hermes send``) has
nothing to link, so its plugin asks for one here (``SessionReader.record_delivery``). The caller checks that
the plugin registered the platform (``hermes_cli.plugin_sdk.delivery_record``); this side checks the request
and owns every write.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import logging
import os
import re
import sqlite3
import stat
import tempfile
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from persistence.core.errors import PersistenceError

if TYPE_CHECKING:
    from persistence.core.identity import SessionId
    from persistence_assembly import Persistence

logger = logging.getLogger(__name__)

RECORD_VERB = "record-delivery"
MAX_TEXT_BYTES = 1024 * 1024
# A text this long still fits the control socket's 64 KiB request, base64-encoded. A longer one is staged.
INLINE_TEXT_BYTES = 40 * 1024
_STAGED_NAME = re.compile(r"delivery-[A-Za-z0-9_]{1,32}\.txt")
MAX_TITLE_CHARS = 80  # leaves room for " #N" under the store's own title limit
_PLATFORM = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_TITLE_ATTEMPTS = 3
_STORE_ERRORS = (PersistenceError, OSError, sqlite3.Error)  # their text can name paths: the log only


def text_bytes(text: str) -> bytes:
    """``text`` as UTF-8. ``ValueError`` when it is empty or too long; it is never cut."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    data = text.encode("utf-8", "replace")
    if len(data) > MAX_TEXT_BYTES:
        raise ValueError(f"text must be at most {MAX_TEXT_BYTES} bytes of UTF-8, not {len(data)}")
    return data


def inline_text(data: bytes) -> dict[str, object]:
    return {"text": base64.b64encode(data).decode("ascii")}


@contextmanager
def staged_text(home: Path, data: bytes) -> Iterator[dict[str, object]]:
    """The request field for a text too long for the socket: a file only this account reads, in the profile's
    ``runtime`` folder, removed on exit. Root hands it to the home's owner, whom the gateway runs as."""
    runtime = home / "runtime"
    owner = home.stat()
    as_root = os.name == "posix" and os.geteuid() == 0  # windows-footgun: ok — guarded by os.name
    if not runtime.is_dir():
        runtime.mkdir(exist_ok=True)
        if as_root:
            os.chown(runtime, owner.st_uid, owner.st_gid)  # windows-footgun: ok — POSIX root only
    fd, name = tempfile.mkstemp(prefix="delivery-", suffix=".txt", dir=runtime)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(data)
        if as_root:
            os.chown(name, owner.st_uid, owner.st_gid)  # windows-footgun: ok — POSIX root only
        yield {"text_file": os.path.basename(name)}
    finally:
        with contextlib.suppress(OSError):
            os.unlink(name)


def _read_staged(home: Path, name: Any) -> bytes:
    """A file :func:`staged_text` made: named, never a path, and a plain file of this account or the home's owner."""
    if not isinstance(name, str) or not _STAGED_NAME.fullmatch(name):
        raise ValueError("text_file is not a staged delivery")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(home / "runtime" / name, flags)
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("the staged text is not a plain file")
            if os.name == "posix" and info.st_uid not in (os.geteuid(), home.stat().st_uid):  # windows-footgun: ok
                raise ValueError("the staged text belongs to another account")
            return file.read(MAX_TEXT_BYTES + 1)  # one over: the bound check refuses it
    except OSError:
        raise ValueError("the staged text could not be read") from None


def _request_text(home: Path, params: dict) -> str:
    try:
        staged = params.get("text_file")
        data = base64.b64decode(params["text"], validate=True) if staged is None else _read_staged(home, staged)
        text = data.decode("utf-8")
    except (KeyError, TypeError, binascii.Error, UnicodeDecodeError):
        raise ValueError("text is not valid UTF-8") from None
    text_bytes(text)  # the same bounds, whoever asked
    return text


def _free_title(store: Persistence, title: str) -> str:
    """``title``, or its next ``#N`` when a session holds it. ``Bot Chat`` names the profile's canonical chat
    even while no session has it, so a delivery never takes it."""
    from persistence.conversation.sessions import CANONICAL_BOT_CHAT_TITLE
    if title != CANONICAL_BOT_CHAT_TITLE and store.sessions.get_by_title(title) is None:
        return title
    numbered = store.sessions.next_title_in_lineage(title)
    return f"{numbered} #2" if numbered == CANONICAL_BOT_CHAT_TITLE else numbered


def _set_title(store: Persistence, session_id: SessionId, title: Optional[str]) -> None:
    """Best effort: the transcript is saved, and a title must not cost the caller its id."""
    from persistence.conversation.sessions import TitleConflict, sanitize_title
    try:
        wanted = sanitize_title((title or "")[:MAX_TITLE_CHARS])
        if wanted is None:
            return
        for _ in range(_TITLE_ATTEMPTS):
            try:
                store.sessions.set_title(session_id, _free_title(store, wanted))
                return
            except TitleConflict:  # another delivery took the number between the read and the write
                continue
        store.sessions.set_title(session_id, f"{wanted} ({session_id[-8:]})")
    except (*_STORE_ERRORS, ValueError):
        logger.warning("Delivery session %s was saved without its title", session_id, exc_info=True)


def _saved_answer(store: Persistence, session_id: SessionId) -> dict[str, object]:
    """The answer for a delivery already committed: its row, or that it was saved when the row cannot be read."""
    from hermes_cli.plugin_sdk.sessions import _info
    try:
        record = store.sessions.get(session_id)
    except _STORE_ERRORS:
        logger.warning("Delivery session %s was saved but could not be read back", session_id, exc_info=True)
        record = None
    if record is None:
        return {"error": f"its session {session_id} could not be read back", "outcome": "saved"}
    try:
        last_active = store.sessions.last_active(session_id)
    except _STORE_ERRORS:
        logger.warning("Delivery session %s: its last activity could not be read", session_id, exc_info=True)
        last_active = None
    return {"session": _info(record, last_active)}


def _names_own_sessions(platform: str) -> bool:
    """Whether *platform* is a ``source`` Hermes gives its own sessions. Lookups such as ``hermes --continue``
    would take a delivery stored under it for the user's chat, a worker's run or a subagent's transcript."""
    from gateway.session_listing import _LOCAL_SOURCES
    from hermes_cli.session_listing import SUBAGENT_SOURCE
    from persistence.authority.vocabulary import LEGACY_LOCAL_SOURCES
    from persistence.conversation.sessions import INTERNAL_LISTING_SOURCES
    return platform.lower() in {*LEGACY_LOCAL_SOURCES, *_LOCAL_SOURCES, *INTERNAL_LISTING_SOURCES, SUBAGENT_SOURCE}


def _write(home: Path, platform: str, text: str, title: Optional[str], scheduled: bool) -> dict[str, object]:
    from gateway.session_ingress_media import native_inputs_root
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId
    from persistence_assembly import open_persistence, profile_scope
    session_id = SessionId(f"{platform}_delivery_{uuid.uuid4().hex}")
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession(session_id=session_id, source="cron" if scheduled else platform))
        try:
            store.messages.append(session_id, NewMessage(role="assistant", content=text))
            # Nothing else ends it, and retention prunes only ended sessions. A reply in it reopens it.
            store.sessions.end(session_id, "delivery_complete")
        except BaseException as failure:
            try:
                store.sessions.discard_unadmitted(session_id, media_root=str(native_inputs_root()))
            except _STORE_ERRORS:
                # Append commits before end. If cleanup also failed, a retry could save a second copy.
                logger.warning("Could not confirm removal of delivery session %s", session_id, exc_info=True)
                if isinstance(failure, _STORE_ERRORS):
                    return {"error": f"could not confirm removal of session {session_id}", "outcome": "unconfirmed"}
            raise
        _set_title(store, session_id, title)
        return _saved_answer(store, session_id)


def record_delivery(runner: Any, params: dict) -> dict[str, object]:
    """Return a session or an error. An error means nothing was saved unless ``outcome`` is ``saved``
    or ``unconfirmed``; ``refused`` is the caller's ``PermissionError``. Any thread; blocks on the store."""
    from gateway.run_platform_reconcile import requested_profile
    from hermes_cli.plugin_sdk.policy import owner_profile_scope
    home, platform, title = params.get("home"), params.get("platform"), params.get("title")
    if not isinstance(home, str) or not home or requested_profile(runner, params)[1] is not None:
        return {"error": "this gateway does not serve the profile"}
    if not isinstance(platform, str) or not _PLATFORM.fullmatch(platform):
        return {"error": "a platform name is required"}
    if _names_own_sessions(platform):
        return {"error": f"Hermes uses the name {platform!r} for its own sessions, so no delivery can be saved "
                         "for a platform called that", "outcome": "refused"}
    if title is not None and not isinstance(title, str):
        return {"error": "title must be a string"}
    try:
        text = _request_text(Path(home), params)
    except ValueError as exc:
        return {"error": str(exc)}
    try:
        with owner_profile_scope(Path(home)):
            return _write(Path(home), platform, text, title, params.get("scheduled") is True)
    except _STORE_ERRORS as exc:
        logger.warning("Could not save a %s delivery: %s", platform, exc)
        return {"error": "the profile's session store is unavailable"}


def record_delivery_verb(runner: Any) -> Callable[[dict], dict]:
    """Control-socket handler. Params: ``home`` (the profile's), ``platform``, the text (:func:`inline_text`
    or :func:`staged_text`), ``title`` and ``scheduled``. Runs on the socket executor, so the store never blocks the gateway loop."""

    def _handler(params: dict) -> dict:
        return record_delivery(runner, params)

    return _handler
