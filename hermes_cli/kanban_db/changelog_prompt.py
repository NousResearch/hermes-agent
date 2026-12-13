"""Feature-completion changelog prompt (card t_5491f1b5).

When the LAST open card of a feature reaches ``done``, the board files one
card for the changelog seat (default ``principal-engineer``) asking for a
single changelog entry covering that feature: feature slug, every card of
the group, and the PR URL + merge commit recorded on each card. Levi writes
``CHANGELOG-elight.md``, commits via a small PR, and bumps the version.
Release tagging stays with Evan + ops (out of this seam).

Grouping (Evan's rules, 2026-12-09): a feature's cards share the ``feature``
tag from card t_50207eb5; a card with NO feature is a feature of one card.
A member counts as closed only at ``done``/``archived``, so a sibling still
in ``review`` (or anywhere else open) keeps the feature — and the prompt —
waiting. No merged PR recorded anywhere in the group means nothing shipped
(RCA/docs-style work), so no changelog entry is asked for.

Fires once per completion: the idempotency key is
``changelog:<feature-slug>:<generation>`` (generation = closed members when
the group closed; the card id stands in for untagged cards). Reopening a
member and re-completing it recomputes the same key, and an existing
non-archived prompt card is reused instead of a second one being filed.
Extending the feature with a new card raises the generation on its next
closure, which asks for the next entry.

Activation follows the ``hermes_cli.reviewer_roles`` seam and contract: the
section lives in the BASE-home ``config.yaml`` (workers are profile-scoped;
the board's policy is owned by the base home). A board without the section —
or with an unparseable one — keeps byte-for-byte old behaviour; a malformed
table must never crash a completion.

    kanban:
      changelog_prompt:
        assignee: principal-engineer   # optional; this is the default
        enabled: true                  # optional kill switch

Package internals are resolved lazily through the facade at call time (this
module is loaded by the package ``__init__``; top-level imports back into the
package would deadlock the cycle — same discipline as ``deployer_seat``).
"""
from __future__ import annotations

import logging
import sqlite3
from typing import Any, Optional

from hermes_cli.kanban_db.microhelpers import _json_dict, _row_get

logger = logging.getLogger(__name__)

DEFAULT_ASSIGNEE = "principal-engineer"
# created_by marker on prompt cards. Doubles as the recursion guard: a card
# filed by this seam must never itself trigger a changelog prompt.
PROMPT_CREATOR = "changelog-orchestrator"
_CLOSED_STATUSES = frozenset({"done", "archived"})
_EVENT_FIRED = "changelog_prompt_fired"
_EVENT_SKIPPED = "changelog_prompt_skipped"


def _normalize_settings(doc: Any) -> Optional[dict]:
    """``kanban.changelog_prompt`` from a parsed config doc; ``None`` when the
    section is absent/disabled/malformed (each problem logged, never raised)."""
    if not isinstance(doc, dict):
        return None
    section = (doc.get("kanban") or {}).get("changelog_prompt") if isinstance(doc.get("kanban"), dict) else None
    if section is None:
        return None
    if not isinstance(section, dict):
        logger.warning("changelog_prompt: section is not a mapping; feature inactive")
        return None
    if section.get("enabled") is False:
        return None
    assignee_raw = section.get("assignee")
    if assignee_raw is not None and not isinstance(assignee_raw, str):
        logger.warning("changelog_prompt: assignee %r is not a string; feature inactive", assignee_raw)
        return None
    assignee = (assignee_raw or "").strip() or DEFAULT_ASSIGNEE
    return {"assignee": assignee}


def load_changelog_prompt_settings() -> Optional[dict]:
    """The live changelog policy, or ``None`` when this board does not run it.

    Fail-soft by contract (same as :mod:`hermes_cli.reviewer_roles`, whose
    base-home config seam it reuses): an unreadable or malformed file
    deactivates the feature instead of raising into ``complete_task``.
    """
    from hermes_cli import reviewer_roles as _rr

    path = _rr.base_home_config_path()
    try:
        from hermes_cli.config_backend import read_config_doc_readonly

        doc = read_config_doc_readonly(path)
    except FileNotFoundError:
        return None
    except Exception as exc:  # health: allow BLE001 -- fail soft is the documented contract
        logger.warning("changelog_prompt: cannot read %s (%s); feature inactive", path, exc)
        return None
    try:
        return _normalize_settings(doc)
    except Exception as exc:  # health: allow BLE001 -- a config read never raises into the board
        logger.warning("changelog_prompt: malformed section in %s (%s); feature inactive", path, exc)
        return None


def _pr_url(meta: dict) -> Optional[str]:
    """Published PR URL from completion metadata (``published_pr`` wins)."""
    from hermes_cli.kanban_pr_acceptance import _PR

    for key in ("published_pr", "pr"):
        value = meta.get(key)
        if isinstance(value, str) and _PR.fullmatch(value.strip()):
            return value.strip()
    return None


def _merge_commit(meta: dict) -> Optional[str]:
    for key in ("merge_commit", "merge_sha"):
        value = meta.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _pr_facts(conn: sqlite3.Connection, member_ids: list[str]) -> dict[str, dict]:
    """``{task_id: {pr_url, merge_commit}}`` from each member's completed runs.

    Newest completed run wins per field. This is the board's own record; the
    ``pr-merged`` contract is what proves the merge happened — a run's
    metadata is only where the worker/seat wrote it.
    """
    facts: dict[str, dict[str, Optional[str]]] = {
        tid: {"pr_url": None, "merge_commit": None} for tid in member_ids
    }
    marks = ",".join("?" * len(member_ids))
    rows = conn.execute(
        f"SELECT task_id, metadata FROM task_runs "
        f"WHERE outcome = 'completed' AND task_id IN ({marks}) ORDER BY id DESC",
        tuple(member_ids),
    ).fetchall()
    for row in rows:
        fact = facts[_row_get(row, "task_id")]
        meta = _json_dict(_row_get(row, "metadata"))
        if fact["pr_url"] is None:
            fact["pr_url"] = _pr_url(meta)
        if fact["merge_commit"] is None:
            fact["merge_commit"] = _merge_commit(meta)
    return facts


def _group_members(conn: sqlite3.Connection, card: sqlite3.Row) -> list[sqlite3.Row]:
    """Every card of the completed card's feature; an untagged card is a
    feature of one card (Evan's rule), so its group is just itself."""
    feature = card["feature"]
    if not feature:
        return [card]
    return conn.execute(
        "SELECT id, title, status, tenant FROM tasks WHERE feature = ? ORDER BY created_at",
        (feature,),
    ).fetchall()


def _prompt_body(feature: Optional[str], key: str, members: list[sqlite3.Row],
                 facts: dict[str, dict], *, assignee: str) -> str:
    label = feature or f"single-card feature {members[0]['id']}"
    lines = [
        f"Feature **{label}** is complete: its last open card closed. Write one "
        f"changelog entry for it (you, {assignee}, are the changelog seat).",
        "",
        "## Cards in this feature",
    ]
    for row in members:
        fact = facts[row["id"]]
        pr = fact["pr_url"] or "no PR recorded"
        merge = f" (merge commit `{fact['merge_commit']}`)" if fact["merge_commit"] else ""
        lines.append(f"- `{row['id']}` — {row['title']}: {pr}{merge}")
    lines += [
        "",
        "## The rules (Evan, 2026-12-09)",
        "- Changelog file: `CHANGELOG-elight.md` in elight/hermes-agent.",
        "- Semver: fixes-only feature = patch bump; new feature = minor; breaking = major (not expected).",
        "- Numbering restarts from our current release tag (the repo already has `v1.0.0` and "
        "`elight-stable-1.0.0-beta`); pick the base when writing the first entry.",
        "- Write the entry, commit it to main via a small PR, and bump the version.",
        "- Release (tag the changelog commit, push, `hermes update --no-restart`, restart "
        "gateway/services) is Evan's call to ops — not this card.",
        "",
        f"Idempotency key for this completion: `{key}`.",
    ]
    return "\n".join(lines)


def _fire(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    from hermes_cli import kanban_db as _kb

    settings = load_changelog_prompt_settings()
    if settings is None:
        return None
    card = conn.execute(
        "SELECT id, title, feature, status, tenant, created_by FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    if card is None or card["created_by"] == PROMPT_CREATOR:
        return None  # unknown card, or this seam's own prompt card closing
    members = _group_members(conn, card)
    if any(row["status"] not in _CLOSED_STATUSES for row in members):
        return None  # feature still open: a sibling card is not done/archived yet
    member_ids = [row["id"] for row in members]
    facts = _pr_facts(conn, member_ids)
    if not any(fact["pr_url"] for fact in facts.values()):
        return None  # nothing shipped: no PR in the group, nothing for the changelog
    slug = card["feature"] or card["id"]
    key = f"changelog:{slug}:{len(members)}"
    # Pre-check only decides WHICH audit event to book; the authoritative
    # dedup lives inside create_task (non-archived key match returns the
    # existing card instead of a duplicate).
    existing = conn.execute(
        "SELECT id FROM tasks WHERE idempotency_key = ? AND status != 'archived' "
        "ORDER BY created_at DESC LIMIT 1",
        (key,),
    ).fetchone()
    prompt_id = _kb.create_task(
        conn,
        title=f"Changelog entry: {slug}",
        body=_prompt_body(card["feature"], key, members, facts, assignee=settings["assignee"]),
        assignee=settings["assignee"],
        created_by=PROMPT_CREATOR,
        tenant=card["tenant"],
        workspace_kind="scratch",
        idempotency_key=key,
        creator_task_id=card["id"],
    )
    with _kb.write_txn(conn):
        _kb._append_event(
            conn, task_id,
            _EVENT_SKIPPED if existing is not None else _EVENT_FIRED,
            {"feature": card["feature"], "key": key, "prompt_card": prompt_id,
             "members": member_ids},
        )
    return prompt_id


def maybe_fire_changelog_prompt(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """``complete_task``'s feature-completion hook: file the changelog-entry
    card when this completion closed the last open card of its feature.
    Returns the prompt card id (new or deduped), or ``None`` when nothing
    applied. Fail-soft by contract: a prompt problem never undoes — or
    pretends to undo — a completion that already committed.
    """
    try:
        return _fire(conn, task_id)
    except Exception as exc:  # health: allow BLE001 -- never undo a committed completion
        logger.warning("changelog_prompt: evaluation for %s failed (%s)", task_id, exc)
        return None
