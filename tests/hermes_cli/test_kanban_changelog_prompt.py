"""Feature-completion changelog prompt (card t_5491f1b5).

When the last open card of a feature reaches ``done``, ``complete_task``
files one changelog-entry card for the changelog seat, carrying the feature
slug, every card of the group, and each card's PR URL + merge commit. The
policy section lives in the base-home config; tests redirect
``reviewer_roles.base_home_config_path`` (the seam ``changelog_prompt``
resolves late-bound) at a tmp file, so nothing reads a real
``~/.hermes/config.yaml``. The fixture model follows
``test_deployer_seat_chain.py``.
"""
from __future__ import annotations

import json

import pytest

import hermes_cli.kanban_db as kb
import hermes_cli.reviewer_roles as rr
from hermes_cli.kanban_db.changelog_prompt import _normalize_settings
from hermes_cli.kanban_db_connect import connect as kbc_connect

PR_A = "https://github.com/elight/hermes-agent/pull/901"
PR_B = "https://github.com/elight/hermes-agent/pull/902"
SHA_A = "a" * 40
SHA_B = "b" * 40
CREATOR = "changelog-orchestrator"

PROMPT_YAML = """\
kanban:
  changelog_prompt:
    assignee: principal-engineer
"""


@pytest.fixture()
def conn(tmp_path):
    c = kbc_connect(tmp_path / "kanban.db")
    yield c
    c.close()


@pytest.fixture()
def seat_on(tmp_path, monkeypatch):
    """Activate the changelog prompt (seat principal-engineer; no reviewer_roles
    section, so the decider-seat hand-off stays off)."""
    path = tmp_path / "base-config.yaml"
    path.write_text(PROMPT_YAML, encoding="utf-8")
    monkeypatch.setattr(rr, "base_home_config_path", lambda: path)
    yield path


@pytest.fixture()
def seat_off(monkeypatch, tmp_path):
    """Guarantee the feature is inactive even if the developer's real base-home
    config happens to carry a changelog_prompt section."""
    monkeypatch.setattr(rr, "base_home_config_path", lambda: tmp_path / "absent.yaml")


def _feature_card(conn, title, feature=None):
    tid = kb.create_task(conn, title=title, assignee="builder", feature=feature)
    kb.add_comment(conn, tid, "builder", "deliverable: none")
    return tid


def _implement_and_complete(conn, tid, *, pr=PR_A, merge=SHA_A):
    """builder claims -> completes with PR evidence."""
    run = kb.claim_task(conn, tid, claimer="builder:1")
    assert run is not None
    metadata = {} if pr is None else {"published_pr": pr, "merge_commit": merge}
    assert kb.complete_task(
        conn, tid, summary=f"shipped ({pr})", metadata=metadata,
        expected_run_id=run.current_run_id,
    ) is True
    return tid


def _approve_review_lane(conn, tid, *, pr, merge):
    """builder claims + requests review; the seat approves from ``review``."""
    run = kb.claim_task(conn, tid, claimer="builder:1")
    assert kb.request_review(
        conn, tid, summary="implemented + verified", reviewer="principal-engineer",
        expected_run_id=run.current_run_id,
    ) is True
    review = kb.claim_review_task(conn, tid, claimer="principal-engineer:1", ttl_seconds=300)
    assert review is not None
    assert kb.complete_task(
        conn, tid, summary=f"approved ({pr})",
        metadata={"published_pr": pr, "merge_commit": merge},
        expected_run_id=review.current_run_id,
    ) is True


def _prompt_cards(conn):
    return conn.execute(
        "SELECT id, title, body, assignee, status, feature, idempotency_key "
        "FROM tasks WHERE created_by = ? ORDER BY created_at", (CREATOR,),
    ).fetchall()


def _event_kinds(conn, tid):
    return [e.kind for e in kb.list_events(conn, tid)]


def _event_payload(conn, tid, kind):
    for event in reversed(kb.list_events(conn, tid)):
        if event.kind == kind:
            p = event.payload
            return json.loads(p) if isinstance(p, str) else (p or {})
    return None


# ------------------------------------------------------------------ gating


def test_no_config_section_keeps_old_behaviour(conn, seat_off):
    _implement_and_complete(conn, _feature_card(conn, "Feature work", "changelog"))
    assert _prompt_cards(conn) == []


def test_no_pr_recorded_prompts_nothing(conn, seat_on):
    """A finished feature nobody shipped as code (RCA/docs-style) earns no
    changelog entry: the prompt payload is PR-shaped, no PR means nothing to
    put in the changelog."""
    _implement_and_complete(
        conn, _feature_card(conn, "Investigate flake", "ops-notes"), pr=None,
    )
    assert _prompt_cards(conn) == []


def test_sibling_still_open_blocks_until_it_closes(conn, seat_on):
    a = _feature_card(conn, "Parser branch", "billing")
    kb.create_task(conn, title="Exporter branch", assignee="builder", feature="billing")
    _implement_and_complete(conn, a, pr=PR_A, merge=SHA_A)
    assert _prompt_cards(conn) == []
    assert "changelog_prompt_fired" not in _event_kinds(conn, a)


# ---------------------------------------------------------------- firing


def test_single_card_feature_fires_seat_card(conn, seat_on):
    tid = _implement_and_complete(conn, _feature_card(conn, "Feature work", "changelog"))
    prompts = _prompt_cards(conn)
    assert len(prompts) == 1
    card = prompts[0]
    assert card["assignee"] == "principal-engineer"
    assert card["status"] == "ready"
    assert card["feature"] is None  # never joins a build group (no recursion)
    assert card["idempotency_key"] == "changelog:changelog:1"
    body = card["body"]
    for fact in (tid, "Feature work", PR_A, SHA_A, "CHANGELOG-elight.md"):
        assert fact in body
    payload = _event_payload(conn, tid, "changelog_prompt_fired")
    assert payload is not None and payload["prompt_card"] == card["id"]
    assert payload["members"] == [tid] and payload["key"] == "changelog:changelog:1"


def test_untagged_card_is_a_feature_of_one(conn, seat_on):
    tid = _implement_and_complete(conn, _feature_card(conn, "Fix the flake"))
    prompts = _prompt_cards(conn)
    assert len(prompts) == 1
    assert prompts[0]["idempotency_key"] == f"changelog:{tid}:1"
    assert f"single-card feature {tid}" in prompts[0]["body"]


def test_two_branch_feature_fires_only_after_the_last(conn, seat_on):
    """Branch A done first keeps the feature open (a sibling is not
    done/archived); branch B closing through the review lane closes the
    group and fires exactly one prompt naming both cards and both PRs."""
    a = _feature_card(conn, "Parser branch", "billing")
    b = _feature_card(conn, "Exporter branch", "billing")
    _implement_and_complete(conn, a, pr=PR_A, merge=SHA_A)
    _approve_review_lane(conn, b, pr=PR_B, merge=SHA_B)
    prompts = _prompt_cards(conn)
    assert len(prompts) == 1
    assert prompts[0]["idempotency_key"] == "changelog:billing:2"
    body = prompts[0]["body"]
    for fact in (a, b, "Parser branch", "Exporter branch", PR_A, PR_B, SHA_A, SHA_B):
        assert fact in body
    assert "changelog_prompt_fired" not in _event_kinds(conn, a)
    assert "changelog_prompt_fired" in _event_kinds(conn, b)


def test_archived_sibling_counts_closed(conn, seat_on):
    kb.create_task(conn, title="Dropped sub-feature", assignee="builder", feature="retired")
    dropped = conn.execute("SELECT id FROM tasks WHERE title = 'Dropped sub-feature'").fetchone()["id"]
    assert kb.archive_task(conn, dropped) is True
    _implement_and_complete(conn, _feature_card(conn, "What shipped", "retired"))
    prompts = _prompt_cards(conn)
    assert len(prompts) == 1
    assert prompts[0]["idempotency_key"] == "changelog:retired:2"


# -------------------------------------------------- once-per-completion


def test_reopened_card_does_not_double_fire(conn, seat_on):
    """Reopen + re-complete recomputes the same ``feature+version`` key; the
    existing non-archived prompt card is reused, never duplicated."""
    tid = _implement_and_complete(conn, _feature_card(conn, "Feature work", "changelog"))
    first = _prompt_cards(conn)[0]["id"]
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (tid,))
    rerun = kb.claim_task(conn, tid, claimer="builder:2")
    assert kb.complete_task(
        conn, tid, summary=f"re-shipped ({PR_A})",
        metadata={"published_pr": PR_A, "merge_commit": SHA_A},
        expected_run_id=rerun.current_run_id,
    ) is True
    prompts = _prompt_cards(conn)
    assert [row["id"] for row in prompts] == [first]
    assert "changelog_prompt_skipped" in _event_kinds(conn, tid)


def test_extended_feature_asks_again_next_generation(conn, seat_on):
    """A card later added to the feature raises the generation on its next
    closure — that is a NEW feature completion and earns its own entry ask."""
    a = _feature_card(conn, "Parser branch", "billing")
    b = _feature_card(conn, "Exporter branch", "billing")
    _implement_and_complete(conn, a, pr=PR_A, merge=SHA_A)
    _approve_review_lane(conn, b, pr=PR_B, merge=SHA_B)
    assert [row["idempotency_key"] for row in _prompt_cards(conn)] == ["changelog:billing:2"]
    _implement_and_complete(
        conn, _feature_card(conn, "Follow-up hardening", "billing"),
        pr="https://github.com/elight/hermes-agent/pull/903", merge="c" * 40,
    )
    assert [row["idempotency_key"] for row in _prompt_cards(conn)] == [
        "changelog:billing:2", "changelog:billing:3",
    ]


def test_prompt_card_completion_never_reprompts(conn, seat_on):
    """Levi's changelog card closing (with its own changelog PR) is not a
    feature completion: the recursion guard names the prompt creator."""
    tid = _implement_and_complete(conn, _feature_card(conn, "Feature work", "changelog"))
    pid = _prompt_cards(conn)[0]["id"]
    run = kb.claim_task(conn, pid, claimer="principal-engineer:1")
    assert kb.complete_task(
        conn, pid,
        summary="changelog entry committed (https://github.com/elight/hermes-agent/pull/909)",
        metadata={"published_pr": "https://github.com/elight/hermes-agent/pull/909"},
        expected_run_id=run.current_run_id,
    ) is True
    assert [row["id"] for row in _prompt_cards(conn)] == [pid]
    assert not any(
        k.startswith("changelog_prompt_") for k in _event_kinds(conn, pid)
    )
    assert _event_kinds(conn, tid).count("changelog_prompt_fired") == 1


# ----------------------------------------------------------------- config


def test_assignee_override_is_respected(conn, tmp_path, monkeypatch):
    path = tmp_path / "base-config.yaml"
    path.write_text(
        "kanban:\n  changelog_prompt:\n    assignee: docs-writer\n", encoding="utf-8",
    )
    monkeypatch.setattr(rr, "base_home_config_path", lambda: path)
    _implement_and_complete(conn, _feature_card(conn, "Feature work", "changelog"))
    prompts = _prompt_cards(conn)
    assert [row["assignee"] for row in prompts] == ["docs-writer"]


def test_kill_switch_and_malformed_shapes():
    """Pure policy parsing: absent/enabled:false -> inactive; a non-string
    assignee deactivates instead of filing cards for a garbage profile."""
    assert _normalize_settings({}) is None
    assert _normalize_settings({"kanban": {}}) is None
    assert _normalize_settings({"kanban": {"changelog_prompt": {"enabled": False}}}) is None
    assert _normalize_settings({"kanban": {"changelog_prompt": ["ops"]}}) is None
    assert _normalize_settings({"kanban": {"changelog_prompt": {"assignee": ["ops"]}}}) is None
    assert _normalize_settings({"kanban": {"changelog_prompt": {}}}) == {
        "assignee": "principal-engineer",
    }
