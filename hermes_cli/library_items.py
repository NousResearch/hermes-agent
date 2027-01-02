"""What Hermes made, for the Library: one list per profile, read through the storage interface and never written to the store.

What counts (change the rule here and nowhere else; bump ``CACHE_VERSION`` when you do):

- a file, image or video a generation tool made (``gateway.run_media_append`` names those tools);
- anything a reply delivered with ``MEDIA:``, a ``#media:`` link or an inline image of a local file;
- a local file a reply names as made ("Saved to /x/report.pdf").

Never a web link, never a user's own message (so never an image they pasted), never a tool's working output:
a screenshot the agent took for itself, or a file it read or edited, is listed only when a reply delivers it.

The list is kept in ``<profile>/cache/library_items.json``, one entry per chat, and a chat is read again only
when its own rows changed. A lost or unreadable file costs one full read.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence
from urllib.parse import unquote

from hermes_constants import mkdir_under_hermes_home
from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
from utils import atomic_json_write, read_json_or_empty

_log = logging.getLogger(__name__)

CACHE_VERSION = 3
#: A chat keeps its newest items up to this many; a value longer than the limit is not an address worth keeping.
MAX_ITEMS_PER_CHAT = 400
MAX_VALUE_CHARS = 2048

#: Chats the Library never lists: scheduled runs, board workers and tool sessions. The listing itself leaves out
#: archived and hidden chats and delegated runs, and folds the segments compaction left behind into one chat.
_UNLISTED_SOURCES = ("cron", "kanban", "tool")

_KINDS = {
    "image": frozenset("png jpg jpeg gif webp svg bmp avif heic".split()),
    "video": frozenset("mp4 mov webm mkv avi m4v".split()),
    "document": frozenset("pdf md markdown txt rtf doc docx odt ppt pptx xls xlsx ods csv tsv html htm epub".split()),
}
#: A path in prose is a file only with an ending people recognise; a delivered file needs none.
_NAMED_ENDINGS = frozenset().union(*_KINDS.values(), "json zip tar gz mp3 wav m4a ogg opus flac".split())

_DESTINATION = r"""\(\s*(?:<([^<>\n]+)>|((?:[^\s()]|\([^\s()]*\))+))(?:\s+(?:"[^"\n]*"|'[^'\n]*'))?\s*\)"""
_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]" + _DESTINATION)
_MARKDOWN_LINK = re.compile(r"(?<!!)\[[^\]]+\]" + _DESTINATION)
_LOCAL_PATH = re.compile(r"""(?:^|(?<=[\s("'`]))((?:/|~[\\/]|[A-Za-z]:[\\/]|\\\\)[^\s"'`<>]+)""", re.MULTILINE)
_LOCAL_PREFIX = re.compile(r"(?:/|~[\\/]|[A-Za-z]:[\\/]|\\\\|file://)")
#: ``MEDIA:~/out/brief.md``: a delivery spelled from the home folder.
_HOME_TAG = re.compile(r"""[`"'*_]{0,3}MEDIA:\s*["'`]?~[\\/]""")
#: "Saved to /x/report.pdf": the words before a path, on its own line, that say the reply made it.
_MADE = re.compile(
    r"\b(?:creat(?:e|ed|es|ing)|wr(?:ote|itten)|sav(?:e|ed|es|ing)|generat(?:e|ed|es|ing)|export(?:ed|s|ing)?"
    r"|render(?:ed|s|ing)?|produc(?:e|ed|es|ing))\b", re.IGNORECASE)


def _ending(value: str) -> str:
    name = value.split("?", 1)[0].replace("\\", "/").rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def item_kind(value: str) -> str:
    """``image``, ``video`` or ``document`` by the file's ending; ``file`` for everything else."""
    ending = _ending(value)
    return next((kind for kind, endings in _KINDS.items() if ending in endings), "file")


def _clean(value: str) -> str:
    value = value.strip()
    while len(value) > 1 and value[0] == value[-1] and value[0] in "\"'`":
        value = value[1:-1].strip()
    return re.sub(r"[),.;]+$", "", value.rstrip("`*"))


def _named_as_made(text: str, at: int) -> bool:
    return bool(_MADE.search(text, text.rfind("\n", 0, at) + 1, at))


def _media_link(target: str) -> str:
    """The file a chat's ``#media:`` link names; any other target as written."""
    return unquote(target[len("#media:"):]) if target.startswith("#media:") else target


def _as_written(tag: str, path: str) -> str:
    """A delivered path as the reply spelled it. The delivery expands ``~``; the Library does not, because
    what a person hid or starred is kept under the spelling the reply used."""
    home = os.path.expanduser("~")
    written = _HOME_TAG.match(tag)
    return "~" + path[len(home):] if written and path.startswith(home + os.sep) else path


def _reply_values(text: str) -> Iterator[str]:
    """What one reply delivered or named as made, in the order it appears."""
    if "MEDIA:" in text:
        from gateway.platforms.base import media_tags  # health: allow PLC0415 -- 3k-line adapter base; only a MEDIA reply needs it
        yield from (_as_written(text[start:end], path) for (start, end), path in media_tags(text) if path)
    for shown in _MARKDOWN_IMAGE.finditer(text):
        yield _media_link(shown.group(1) or shown.group(2) or "")
    for link in _MARKDOWN_LINK.finditer(text):
        target = link.group(1) or link.group(2) or ""
        if target.startswith("#media:"):
            yield _media_link(target)
        elif _ending(target) in _NAMED_ENDINGS and _named_as_made(text, link.start()):
            yield target
    for path in _LOCAL_PATH.finditer(text):
        if _ending(_clean(path.group(1))) in _NAMED_ENDINGS and _named_as_made(text, path.start(1)):
            yield path.group(1)


def _generated_values(tool_name: str, content: str) -> Iterator[str]:
    """The files a generation tool reports, called by name or through the deferred ``tool_call``."""
    from gateway.run_media_append import _JSON_MEDIA_TOOL_PATH_FIELDS as generators, _json_payload_media_paths  # health: allow PLC0415 -- pulls the platform adapters; only a generation result needs them

    if tool_name in generators:
        yield from _json_payload_media_paths(tool_name, content)[:1]
        return
    try:
        results = json.loads(content).get("results")
    except (ValueError, AttributeError):
        return
    for result in results if isinstance(results, list) else ():
        if isinstance(result, dict) and result.get("name") in generators:
            answer = result.get("response")
            yield from _json_payload_media_paths(result["name"], answer if isinstance(answer, str) else json.dumps(answer))[:1]


def _identity(value: str) -> str:
    """One spelling per local file, so a chat lists a file once however its replies wrote it."""
    path = unquote(value[len("file://"):]) if value.startswith("file://") else value
    return os.path.normpath(path) if path.startswith(("/", "~")) else path.replace("\\", "/").lower()


def _calls(stored: Sequence[Any]) -> Iterator[tuple[str, str, Any]]:
    """``(id, tool name, arguments)`` of each call an assistant row made."""
    for call in stored:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            continue
        arguments = function.get("arguments")
        try:
            given = json.loads(arguments) if isinstance(arguments, str) else arguments
        except ValueError:
            given = None
        yield str(call.get("id") or ""), str(function.get("name") or ""), given


def _user_device_paths(calls: Iterable[tuple[str, str, Any]]) -> set[str]:
    """Paths whose newest naming tool call ran on the user's computer (``device: user``), not the agent's."""
    where: dict[str, bool] = {}
    for _call_id, _name, given in calls:
        for value in given.values() if isinstance(given, dict) else ():
            if isinstance(value, str) and _LOCAL_PREFIX.match(value):
                where[_identity(value)] = given.get("device") == "user"
    return {path for path, here in where.items() if here}


def _chat_items(store, segments: Sequence[str]) -> list[dict[str, Any]]:
    """The items of one chat, oldest first: its own rows and those of the segments compaction left behind.

    Only replies are read, plus the result row of each generation call one of them made: reading every tool
    result to find the few that matter would read most of the store."""
    from gateway.run_media_append import _JSON_MEDIA_TOOL_PATH_FIELDS as generators  # health: allow PLC0415 -- as in _generated_values

    found: dict[str, dict[str, Any]] = {}
    calls: list[tuple[str, str, Any]] = []

    def add(raw: str, row_id: int, timestamp: float, generated: bool) -> None:
        value = _clean(raw)
        local = bool(_LOCAL_PREFIX.match(value))
        # A generation tool may answer with the address of the image it made; nothing else on the web counts.
        if not value or len(value) > MAX_VALUE_CHARS or not (local or (generated and value.startswith("https://"))):
            return
        # The newest mention wins and moves the file to the end: a report saved again is new again.
        found.pop(_identity(value), None)
        found[_identity(value)] = {
            "kind": item_kind(value), "value": value, "message_id": row_id, "timestamp": timestamp, "local": local}

    for reply in store.messages.read_reply_rows(segments):
        for raw in _reply_values(reply.content):
            add(raw, int(reply.id), reply.timestamp, False)
        made = list(_calls(reply.tool_calls))
        calls.extend(made)
        asked = {call_id: name for call_id, name, given in made
                 if call_id and (name in generators or (name == "tool_call" and any(tool in json.dumps(given) for tool in generators)))}
        # A call's result is one of the rows right after the reply that made it.
        for result in store.messages.read_around(reply.session_id, reply.id, window=len(made)).window if asked else ():
            if result.role == "tool" and result.tool_call_id in asked and isinstance(result.content, str):
                for raw in _generated_values(asked[result.tool_call_id], result.content):
                    add(raw, int(result.id), result.timestamp, True)
    here = _user_device_paths(calls) if found else set()
    return [{**item, "on_user_device": True} if identity in here else item
            for identity, item in list(found.items())[-MAX_ITEMS_PER_CHAT:]]


def _on_this_disk(value: str) -> bool:
    path = unquote(value[len("file://"):]) if value.startswith("file://") else value
    return os.path.exists(os.path.expanduser(path))


def profile_library_items(name: str, store) -> list[dict[str, Any]]:
    """Every item of one profile's chats, as the Library lists them, read through the open *store*."""
    path = Path(store.scope.profile_dir) / "cache" / "library_items.json"
    kept = read_json_or_empty(path) or {}
    held_chats = kept.get("chats") if kept.get("version") == CACHE_VERSION else None
    known: dict[str, Any] = held_chats if isinstance(held_chats, dict) else {}
    chats: dict[str, Any] = {}
    listed: list[dict[str, Any]] = []
    for entry in store.sessions.list_sessions(
            SessionQuery(exclude_sources=_UNLISTED_SOURCES, order=SessionOrder.LAST_ACTIVE),
            SessionWindow(limit=None), compact_rows=True, include_preview=False):
        chat = str(entry.session.session_id)
        segments = [str(segment) for segment in entry.lineage_ids] or [chat]
        # What the listing says about a chat's rows: they changed only if this did.
        revision = [segments, entry.session.message_count, entry.last_active]
        held = known.get(chat)
        current = isinstance(held, dict) and held.get("revision") == revision
        items: list[dict[str, Any]] = held["items"] if current else _chat_items(store, segments)
        chats[chat] = {"revision": revision, "items": items}
        for item in items:
            gone = item["local"] and not item.get("on_user_device") and not _on_this_disk(item["value"])
            listed.append({
                "kind": item["kind"], "value": item["value"], "message_id": item["message_id"],
                "timestamp": int(item["timestamp"] * 1000), "session_id": chat,
                "session_title": (entry.session.title or "").strip(),
                "last_active": int((entry.last_active or 0) * 1000), "profile": name,
                **({"on_user_device": True} if item.get("on_user_device") else {}),
                # Not on this disk: deleted, or made in a container or on another machine. The item stays listed.
                **({"missing": True} if gone else {}),
            })
    if chats != known:
        _keep(path, chats)
    return listed


def _keep(path: Path, chats: dict[str, Any]) -> None:
    try:
        mkdir_under_hermes_home(path.parent)
        atomic_json_write(path, {"version": CACHE_VERSION, "chats": chats}, indent=None, mode=0o600)
        # The per-chat files an earlier Library kept beside it; nothing reads them now.
        shutil.rmtree(path.with_suffix(""), ignore_errors=True)
    except OSError:
        _log.warning("could not keep the Library list; the next read builds it again", exc_info=True)


def forget_chats(profile_dir: Path, session_ids: Iterable[str]) -> None:
    """Drop deleted chats from the kept list, so their file names leave the disk with them and not at the next
    Library read. A chat that counts one of them among its segments is dropped too, to be read again.

    Never raises: a list that will not be written must not block the delete's other clean-up. Such a list is
    removed whole, which costs one full read."""
    gone = {str(session_id) for session_id in session_ids}
    path = Path(profile_dir) / "cache" / "library_items.json"
    try:
        kept = read_json_or_empty(path) or {}
        chats = kept.get("chats")
        if not gone or not isinstance(chats, dict):
            return
        left = {chat: entry for chat, entry in chats.items() if chat not in gone and not gone.intersection(_segments_of(entry))}
        if len(left) != len(chats):
            atomic_json_write(path, {**kept, "chats": left}, indent=None, mode=0o600)
    except (OSError, ValueError):
        _log.warning("could not drop deleted chats from the Library list; removing the list", exc_info=True)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            _log.warning("could not remove the Library list", exc_info=True)


def _segments_of(entry: Any) -> list[str]:
    """The segment ids a kept chat was read from (the first part of its revision)."""
    revision = entry.get("revision") if isinstance(entry, dict) else None
    segments = revision[0] if isinstance(revision, list) and revision else None
    return [str(segment) for segment in segments] if isinstance(segments, list) else []
