"""Addressed posts on a Kanban swarm's shared blackboard.

A post is a typed comment on the swarm root with explicit recipients (card ids
or groups such as ``@workers``), a per-swarm sequence number and a stable post
id. Recipients come only from the structured ``to`` list: an ``@name`` that
appears inside the text (a quoted diff, say) addresses nobody.

Delivery is pull-based: each card keeps a cursor (the highest sequence it has
acknowledged) and reads its inbox from it. A card that has nothing left to do
until someone answers it parks with :func:`wait_for_posts`: the existing
``scheduled`` park, plus a wait marker on the blackboard. Only a post addressed
to a card that is parked this way puts it back on the board, where the normal
dispatcher picks it up; no model is polled while it waits, and running, done
or unrelated cards are never touched. Replaying a post (same id) is a no-op,
so each recipient gets it once.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import dataclasses
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_schedule as kbs
from hermes_cli.kanban_swarm import latest_blackboard, post_blackboard_update

POST_PREFIX = "[swarm:post] "
POST_KINDS = ("note", "question", "answer", "request", "handoff")
_ROLE_GROUPS = ("workers", "verifier", "synthesizer", "all")


@dataclass(frozen=True)
class SwarmPost:
    seq: int
    post_id: str
    author: str
    kind: str
    text: str
    recipients: tuple[str, ...]
    to: tuple[str, ...]
    # Root-card comment that stores the post (its source link); not part of
    # the stored payload or of post identity.
    comment_id: Optional[int] = field(default=None, compare=False)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PostResult:
    post: SwarmPost
    duplicate: bool
    woken: tuple[str, ...]


def _members(conn: sqlite3.Connection, root_id: str) -> tuple[dict[str, list[str]], set[str]]:
    """``(groups, member_ids)`` from the root's topology and scope map."""
    board = latest_blackboard(conn, root_id)
    topo = board.get("topology")
    if not isinstance(topo, dict):
        raise ValueError(f"{root_id} is not a swarm root (no topology on its blackboard)")
    workers = [str(x) for x in topo.get("worker_ids", []) if x]
    verifier, synthesizer = str(topo.get("verifier_id") or ""), str(topo.get("synthesizer_id") or "")
    groups: dict[str, list[str]] = {
        "workers": workers,
        "verifier": [verifier] if verifier else [],
        "synthesizer": [synthesizer] if synthesizer else [],
    }
    groups["all"] = groups["workers"] + groups["verifier"] + groups["synthesizer"]
    scope = board.get("scope_map")
    if isinstance(scope, dict):
        for entry in scope.get("workers", []):
            if isinstance(entry, dict) and entry.get("group") and entry.get("task_id"):
                name = str(entry["group"])
                if name not in _ROLE_GROUPS:
                    groups.setdefault(name, []).append(str(entry["task_id"]))
    return groups, set(groups["all"])


def resolve_recipients(conn: sqlite3.Connection, root_id: str, to: Sequence[str]) -> tuple[str, ...]:
    """Card ids addressed by ``to`` (ids and ``@group`` names), in order, no
    duplicates. ``ValueError`` for an unknown group or a non-member id."""
    groups, members = _members(conn, root_id)
    resolved: list[str] = []
    for raw in to:
        target = (raw or "").strip()
        if not target:
            continue
        if target.startswith("@"):
            name = target[1:]
            if name not in groups:
                raise ValueError(f"unknown swarm group {target!r}; known: "
                                 + ", ".join("@" + g for g in sorted(groups)))
            ids = groups[name]
        elif target in members:
            ids = [target]
        else:
            raise ValueError(f"{target!r} is not a card in swarm {root_id}")
        resolved.extend(i for i in ids if i not in resolved)
    if not resolved:
        raise ValueError("a post needs at least one recipient (card id or @group)")
    return tuple(resolved)


def list_posts(conn: sqlite3.Connection, root_id: str) -> list[SwarmPost]:
    posts: list[SwarmPost] = []
    for comment in kb.list_comments(conn, root_id):
        body = comment.body or ""
        if not body.startswith(POST_PREFIX):
            continue
        try:
            data = json.loads(body[len(POST_PREFIX):])
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("seq"), int):
            continue
        posts.append(SwarmPost(
            seq=data["seq"], post_id=str(data.get("post_id") or ""), author=comment.author,
            kind=str(data.get("kind") or "note"), text=str(data.get("text") or ""),
            recipients=tuple(str(r) for r in data.get("recipients") or ()),
            to=tuple(str(t) for t in data.get("to") or ()),
            comment_id=comment.id,
        ))
    return sorted(posts, key=lambda p: (p.seq, p.comment_id or 0))


def _default_post_id(author: str, recipients: Sequence[str], kind: str, text: str) -> str:
    blob = json.dumps([author, sorted(recipients), kind, text], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _cursor(board: dict[str, Any], task_id: str) -> int:
    value = board.get(f"cursor:{task_id}")
    return value if isinstance(value, int) else 0


def inbox(conn: sqlite3.Connection, root_id: str, task_id: str) -> list[SwarmPost]:
    """Posts addressed to ``task_id`` past its acknowledged cursor."""
    cursor = _cursor(latest_blackboard(conn, root_id), task_id)
    return [p for p in list_posts(conn, root_id) if task_id in p.recipients and p.seq > cursor]


def ack(conn: sqlite3.Connection, root_id: str, task_id: str, *, seq: int, author: str) -> int:
    """Advance ``task_id``'s delivery cursor to ``seq`` (never backwards)."""
    _groups, members = _members(conn, root_id)
    if task_id not in members:
        raise ValueError(f"{task_id!r} is not a card in swarm {root_id}")
    current = _cursor(latest_blackboard(conn, root_id), task_id)
    if seq > current:
        post_blackboard_update(conn, root_id, author=author, key=f"cursor:{task_id}", value=seq)
        return seq
    return current


def _is_waiting(board: dict[str, Any], task: Optional[kb.Task]) -> bool:
    return bool(task is not None and task.status == "scheduled" and board.get(f"wait:{task.id}"))


def _wake(conn: sqlite3.Connection, root_id: str, recipients: Sequence[str], author: str) -> tuple[str, ...]:
    board = latest_blackboard(conn, root_id)
    woken: list[str] = []
    for task_id in recipients:
        if not _is_waiting(board, kb.get_task(conn, task_id)):
            continue
        post_blackboard_update(conn, root_id, author=author, key=f"wait:{task_id}", value=None)
        if kb.unblock_task(conn, task_id):
            woken.append(task_id)
    return tuple(woken)


def post_message(
    conn: sqlite3.Connection, root_id: str, *, author: str, to: Sequence[str], text: str,
    kind: str = "note", post_id: Optional[str] = None,
) -> PostResult:
    """Append one addressed post; wake recipients that are parked waiting for
    posts. Replaying the same ``post_id`` returns the original post and wakes
    nobody. Without ``post_id`` the id is derived from author, recipients,
    kind and text, so an exact replay is recognised."""
    author, text = (author or "").strip(), (text or "").strip()
    if not author:
        raise ValueError("post author is required")
    if not text:
        raise ValueError("post text is required")
    if kind not in POST_KINDS:
        raise ValueError(f"post kind must be one of {', '.join(POST_KINDS)}")
    recipients = resolve_recipients(conn, root_id, to)
    pid = (post_id or "").strip() or _default_post_id(author, recipients, kind, text)
    with kb.write_txn(conn):
        posts = list_posts(conn, root_id)
        for existing in posts:
            if existing.post_id == pid:
                return PostResult(existing, True, ())
        post = SwarmPost(
            seq=(posts[-1].seq + 1) if posts else 1, post_id=pid, author=author, kind=kind,
            text=text, recipients=recipients, to=tuple(t.strip() for t in to if t.strip()),
        )
        payload = {k: v for k, v in post.as_dict().items() if k not in ("author", "comment_id")}
        comment_id = kb.add_comment(conn, root_id, author=author,
                                    body=POST_PREFIX + json.dumps(payload, ensure_ascii=False, sort_keys=True))
        post = dataclasses.replace(post, comment_id=comment_id)
    return PostResult(post, False, _wake(conn, root_id, recipients, author))


def wait_for_posts(
    conn: sqlite3.Connection, root_id: str, task_id: str, *, author: str,
    until: Optional[str] = None, expected_run_id: Optional[int] = None,
) -> str:
    """Park ``task_id`` until a post addressed to it arrives (or ``until``).

    Returns ``"unread"`` without parking when the inbox already holds posts,
    ``"waiting"`` once parked, ``"refused"`` when the card cannot be parked.
    """
    _groups, members = _members(conn, root_id)
    if task_id not in members:
        raise ValueError(f"{task_id!r} is not a card in swarm {root_id}")
    if inbox(conn, root_id, task_id):
        return "unread"
    post_blackboard_update(conn, root_id, author=author, key=f"wait:{task_id}", value=True)
    parked = kbs.schedule_task(
        conn, task_id, reason=f"waiting for swarm posts on {root_id}", until=until,
        expected_run_id=expected_run_id,
    )
    if not parked:
        post_blackboard_update(conn, root_id, author=author, key=f"wait:{task_id}", value=None)
        return "refused"
    # A post that landed between the inbox check and the park saw no parked
    # card; wake now instead of sleeping on undelivered mail.
    if inbox(conn, root_id, task_id) and _wake(conn, root_id, (task_id,), author):
        return "unread"
    return "waiting"
