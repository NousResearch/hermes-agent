"""Contract cases for the prompt-refresh epochs on ``SessionRepository``: one counter orders profile-wide and per-session requests, a session reads the newer of the two, and a compression child keeps the epoch its parent's prompt was built at."""

from __future__ import annotations

import pytest

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession


def test_no_request_reads_epoch_zero(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession("pr-none", "cli"))
    assert store.sessions.prompt_refresh_epoch("pr-none") == 0
    assert store.sessions.prompt_refresh_epoch("pr-absent") == 0


def test_one_counter_orders_profile_and_session_requests(backend, scope_a):
    store = backend.open(scope_a)
    for sid in ("pr-a", "pr-b"):
        store.sessions.create(NewSession(sid, "cli"))
    assert store.sessions.request_prompt_refresh() == 1
    assert (store.sessions.prompt_refresh_epoch("pr-a"), store.sessions.prompt_refresh_epoch("pr-b")) == (1, 1)
    # A session request takes the next epoch of the shared counter and applies to that session only.
    assert store.sessions.request_prompt_refresh("pr-a") == 2
    assert (store.sessions.prompt_refresh_epoch("pr-a"), store.sessions.prompt_refresh_epoch("pr-b")) == (2, 1)
    # The next profile request is newer than every session request.
    assert store.sessions.request_prompt_refresh() == 3
    assert (store.sessions.prompt_refresh_epoch("pr-a"), store.sessions.prompt_refresh_epoch("pr-b")) == (3, 3)
    # A session request counts past the session epochs too, and a session never seen reads the profile epoch.
    assert store.sessions.request_prompt_refresh("pr-b") == 4
    assert store.sessions.request_prompt_refresh("pr-b") == 5
    assert (store.sessions.prompt_refresh_epoch("pr-a"), store.sessions.prompt_refresh_epoch("pr-b")) == (3, 5)
    assert store.sessions.prompt_refresh_epoch("pr-absent") == 3


def test_epochs_are_per_profile(backend, scope_a, scope_b):
    store_a = backend.open(scope_a)
    store_b = backend.open(scope_b)
    store_a.sessions.create(NewSession("pr-iso", "cli"))
    store_b.sessions.create(NewSession("pr-iso", "cli"))
    store_a.sessions.request_prompt_refresh()
    store_a.sessions.request_prompt_refresh("pr-iso")
    assert store_b.sessions.prompt_refresh_epoch("pr-iso") == 0
    assert store_b.sessions.request_prompt_refresh() == 1
    assert store_a.sessions.prompt_refresh_epoch("pr-iso") == 2


def test_count_with_stored_prompt_counts_sessions_a_refresh_rebuilds(backend, scope_a, scope_b):
    store = backend.open(scope_a)
    assert store.sessions.count_with_stored_prompt() == 0
    store.sessions.create(NewSession("pr-created", "cli", system_prompt="created prompt"))
    store.sessions.create(NewSession("pr-updated", "cli"))
    store.sessions.create(NewSession("pr-bare", "cli"))
    store.sessions.update_system_prompt("pr-updated", "updated prompt")
    assert store.sessions.count_with_stored_prompt() == 2
    store.sessions.update_system_prompt("pr-updated", None)
    assert store.sessions.count_with_stored_prompt() == 1
    assert backend.open(scope_b).sessions.count_with_stored_prompt() == 0


def test_prompt_refresh_summary_counts_only_current_stored_prompts(backend, scope_a, scope_b):
    from persistence.conversation.sessions import PromptRefreshSummary

    store = backend.open(scope_a)
    sessions = store.sessions
    sessions.create(NewSession("pr-bare", "cli"))
    sessions.create(NewSession("pr-root", "cli", system_prompt="before compression"))
    store.lineage.publish_compression_child(
        "pr-root", CompressionChild("pr-tip", "cli"), [NewMessage("user", "summary", timestamp=1.0)],
        require_compression_lease=False,
    )
    sessions.update_system_prompt("pr-tip", "after compression")
    sessions.create(NewSession("pr-b", "cli", system_prompt="other"))
    sessions.request_prompt_refresh("pr-tip")
    assert sessions.prompt_refresh_summary() == PromptRefreshSummary(pending_open=1, not_requested=1)
    sessions.patch_model_config("pr-tip", {"prompt_refresh_epoch": 1})
    sessions.patch_model_config("pr-b", {"prompt_refresh_epoch": "2"})
    sessions.end("pr-b", "done")
    assert sessions.request_prompt_refresh() == 2
    summary = sessions.prompt_refresh_summary()
    assert summary == PromptRefreshSummary(profile_epoch=2, pending_open=1, pending_ended=1)
    assert summary.pending == 2
    sessions.patch_model_config("pr-tip", {"prompt_refresh_epoch": 2})
    assert sessions.prompt_refresh_summary() == PromptRefreshSummary(profile_epoch=2, applied=1, pending_ended=1)
    assert backend.open(scope_b).sessions.prompt_refresh_summary() == PromptRefreshSummary()


def test_interrupted_compression_keeps_the_parent_in_the_summary(backend, scope_a):
    from persistence.conversation.sessions import SessionLineageKind

    sessions = backend.open(scope_a).sessions
    sessions.create(NewSession("pr-orphan", "cli", system_prompt="still current"))
    sessions.end("pr-orphan", "compression")
    sessions.request_prompt_refresh("pr-orphan")
    assert sessions.prompt_refresh_summary().pending == 1
    # A markerless worker is not the chat's continuation, but can have one of its own.
    sessions.create(NewSession("pr-worker", "subagent", parent_session_id="pr-orphan", system_prompt="worker"))
    sessions.end("pr-worker", "compression")
    sessions.create(NewSession("pr-worker-tip", "subagent", parent_session_id="pr-worker"))
    summary = sessions.prompt_refresh_summary()
    assert (summary.pending_open, summary.pending_ended, summary.not_requested) == (0, 1, 0)
    # A fork does not claim the handoff.
    sessions.create(NewSession("pr-fork", "cli", parent_session_id="pr-orphan", lineage_kind=SessionLineageKind.BRANCH))
    assert sessions.prompt_refresh_summary().pending == 1


@pytest.mark.parametrize(("source", "markers"), [
    ("subagent", {"_delegate_from": "pr-chat", "_subagent_id": "worker"}),
    ("local", {"_branched_from": "pr-chat"}),
    ("local", {"_reset_from": "pr-chat"}),
])
def test_inherited_markers_do_not_count_the_previous_segment_twice(backend, scope_a, source, markers):
    store = backend.open(scope_a)
    sessions = store.sessions
    sessions.create(NewSession("pr-chat", "cli"))
    sessions.create(NewSession("pr-run", source, parent_session_id="pr-chat",
                               model_config=markers, system_prompt="before"))
    store.lineage.publish_compression_child(
        "pr-run", CompressionChild("pr-next", "subagent", model_config=markers, system_prompt="after"),
        [NewMessage("user", "summary", timestamp=1.0)], require_compression_lease=False,
    )
    epoch = sessions.request_prompt_refresh()
    sessions.patch_model_config("pr-next", {"prompt_refresh_epoch": epoch})
    summary = sessions.prompt_refresh_summary()
    assert (summary.applied, summary.pending) == (1, 0)


def test_refresh_follows_a_worker_adopted_by_a_chat(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession("pr-adopted", "subagent", model_config={"_chat_adopted": True},
                                     system_prompt="before"))
    store.lineage.publish_compression_child(
        "pr-adopted", CompressionChild("pr-next", "telegram", system_prompt="after"),
        [NewMessage("user", "summary", timestamp=1.0)], require_compression_lease=False,
    )
    store.sessions.request_prompt_refresh()
    assert store.lineage.tip("pr-adopted") == "pr-next"
    summary = store.sessions.prompt_refresh_summary()
    assert (summary.pending_open, summary.pending_ended) == (1, 0)


def test_an_empty_prompt_is_not_replayed(backend, scope_a):
    sessions = backend.open(scope_a).sessions
    sessions.create(NewSession("pr-empty", "cli", system_prompt=""))
    sessions.request_prompt_refresh()
    assert sessions.prompt_refresh_summary().pending == 0


def test_a_compression_child_keeps_the_parents_prompt_refresh_epoch(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession("pr-root", "cli", model_config={"keep": 1}))
    store.sessions.patch_model_config("pr-root", {"prompt_refresh_epoch": 3})
    store.lineage.publish_compression_child(
        "pr-root", CompressionChild("pr-tip", "cli"), [NewMessage("user", "summary", timestamp=1.0)],
        require_compression_lease=False,
    )
    assert store.sessions.get("pr-tip").model_config == {"prompt_refresh_epoch": 3}
