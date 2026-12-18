"""Replay who addressed whom on a swarm's blackboard, up to a chosen post.

A read-only projection over :func:`hermes_cli.swarm_board.posts.list_posts`;
nothing is stored. Posts are taken in sequence order from the swarm root on
the board the connection points at, so another board's posts (or a card id
that is not a member of this swarm) never appear. A post id replayed more
than once is counted once. Message edges (sender → recipient card) are kept
apart from execution blockers (``task_links`` dependencies between the
swarm's cards): a post never unblocks or orders anything.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

from hermes_cli import kanban_db as kb
from hermes_cli.swarm_board.posts import SwarmPost, _members, list_posts


@dataclass(frozen=True)
class SwarmReplay:
    root_id: str
    until_seq: Optional[int]
    total_posts: int
    posts: tuple[SwarmPost, ...]
    edges: tuple[tuple[str, str, int], ...]
    blockers: tuple[tuple[str, str], ...]
    titles: dict[str, str]
    duplicates_ignored: int
    foreign_ignored: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "root_id": self.root_id,
            "until_seq": self.until_seq,
            "total_posts": self.total_posts,
            "posts": [p.as_dict() for p in self.posts],
            "message_edges": [{"from": a, "to": b, "posts": n} for a, b, n in self.edges],
            "execution_blockers": [{"parent": p, "child": c} for p, c in self.blockers],
            "titles": dict(self.titles),
            "duplicates_ignored": self.duplicates_ignored,
            "foreign_ignored": self.foreign_ignored,
        }


def _cutoff(posts: list[SwarmPost], until: Optional[str]) -> Optional[int]:
    """Sequence of the chosen post (post id, ``#N`` or ``N``); ``None`` = all."""
    target = (until or "").strip()
    if not target:
        return None
    for post in posts:
        if post.post_id == target:
            return post.seq
    seq_text = target.removeprefix("#")
    if seq_text.isdigit() and any(p.seq == int(seq_text) for p in posts):
        return int(seq_text)
    raise ValueError(f"no post {target!r} on this swarm's blackboard")


def replay(conn: sqlite3.Connection, root_id: str, *, until: Optional[str] = None) -> SwarmReplay:
    """Interaction view of ``root_id``'s posts through ``until`` (inclusive)."""
    if kb.get_task(conn, root_id) is None:
        raise ValueError(f"{root_id!r} is not a card on this board")
    _groups, members = _members(conn, root_id)
    unique: list[SwarmPost] = []
    seen: set[str] = set()
    duplicates = foreign = 0
    for post in list_posts(conn, root_id):
        if post.post_id in seen:
            duplicates += 1
            continue
        seen.add(post.post_id)
        recipients = tuple(r for r in post.recipients if r in members)
        if not recipients:
            foreign += 1
            continue
        unique.append(dataclasses.replace(post, recipients=recipients))
    cut = _cutoff(unique, until)
    shown = tuple(p for p in unique if cut is None or p.seq <= cut)
    counts = Counter((p.author, r) for p in shown for r in p.recipients)
    blockers = tuple(
        (parent, child) for child in sorted(members) for parent in kb.parent_ids(conn, child)
        if parent in members
    )
    titles = {}
    for tid in members:
        task = kb.get_task(conn, tid)
        titles[tid] = task.title if task else ""
    return SwarmReplay(
        root_id=root_id, until_seq=cut, total_posts=len(unique), posts=shown,
        edges=tuple((a, b, n) for (a, b), n in sorted(counts.items())),
        blockers=blockers, titles=titles, duplicates_ignored=duplicates, foreign_ignored=foreign,
    )


def render(view: SwarmReplay) -> str:
    """Plain-text report for the CLI."""
    def card(tid: str) -> str:
        title = view.titles.get(tid)
        return f"{tid} ({title})" if title else tid

    head = (f"through #{view.until_seq}" if view.until_seq is not None else "all posts")
    lines = [f"Swarm {view.root_id}: {head}, {len(view.posts)} of {view.total_posts} post(s)", "", "Posts:"]
    if not view.posts:
        lines.append("  (none)")
    for p in view.posts:
        lines.append(f"  #{p.seq} [{p.kind}] {p.author} -> {', '.join(card(r) for r in p.recipients)}"
                     f"  (id {p.post_id}, comment {p.comment_id})")
        lines.append(f"      {p.text}")
    lines += ["", "Who addressed whom (message edges):"]
    lines += [f"  {a} -> {card(b)}: {n} post(s)" for a, b, n in view.edges] or ["  (none)"]
    lines += ["", "Execution blockers (card dependencies, not messages):"]
    lines += [f"  {card(p)} blocks {card(c)}" for p, c in view.blockers] or ["  (none)"]
    notes = []
    if view.duplicates_ignored:
        notes.append(f"{view.duplicates_ignored} duplicate delivery(ies) counted once")
    if view.foreign_ignored:
        notes.append(f"{view.foreign_ignored} post(s) addressed outside this swarm ignored")
    if notes:
        lines += ["", "Note: " + "; ".join(notes) + "."]
    return "\n".join(lines)
