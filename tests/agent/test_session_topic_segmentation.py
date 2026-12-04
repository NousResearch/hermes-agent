"""Production lifecycle coverage for opt-in session topic segmentation."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.session_topics import (
    TOPIC_SESSION_CONFIG_KEY,
    TopicSegmentationRuntimeError,
    initialize_topic_segmentation,
    match_existing_topic,
    merge_topic_prompt_context,
    parse_topic_signal,
    prepare_topic_turn,
    process_turn_topic,
    refresh_topic_segmentation,
)


@pytest.fixture
def db(tmp_path: Path):
    from persistence_assembly import open_persistence, profile_scope

    store = open_persistence(profile_scope(home=tmp_path), eager=True)
    from tests.fixtures.storage_seed import seed_session

    seed_session(store, "session", "test")
    yield store
    store.close()


def _conversations(store, session_id: str, *, include_row_ids=True, **kwargs):
    """`get_messages_as_conversation` shape via the repository protocol."""
    from persistence.conversation.messages import ConversationRequest

    rows = store.messages.read_conversation(
        session_id, ConversationRequest(include_row_ids=include_row_ids, **kwargs))
    return [row.as_openai_message() for row in rows]


def _agent(db, *, enabled: bool = True, session_id: str = "session"):
    return SimpleNamespace(
        persistence=db,
        _session_db=db,
        session_id=session_id,
        _topic_segmentation_enabled=enabled,
        _topic_segmentation_default=enabled,
        _active_topic_id=None,
        _persist_user_message_idx=None,
        _active_session_turn_lease_holder=None,
        _session_init_model_config={},
        context_compressor=SimpleNamespace(),
    )


def _append(store, session_id, role, content, *, topic_id=None):
    from persistence.conversation.messages import NewMessage

    return store.messages.append(session_id, NewMessage(
        role=role, content=content, topic_id=topic_id))


def test_fresh_schema_and_legacy_column_reconciliation(tmp_path: Path):
    import persistence_assembly

    scope = persistence_assembly.profile_scope(home=tmp_path)
    state_db = Path(scope.hermes_home_key) / "state.db"
    original = persistence_assembly.open_persistence(scope, eager=True)
    original.close()
    conn = sqlite3.connect(state_db)
    conn.executescript(
        """
        DROP INDEX IF EXISTS idx_messages_topic_active;
        DROP INDEX IF EXISTS idx_session_topics_conversation;
        DROP TABLE IF EXISTS session_topics;
        """
    )
    conn.execute("ALTER TABLE messages DROP COLUMN topic_id")
    conn.commit()
    conn.close()

    store = persistence_assembly.open_persistence(scope, eager=True)
    try:
        with sqlite3.connect(state_db) as check:
            tables = {row[0] for row in check.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )}
            columns = {row[1] for row in check.execute("PRAGMA table_info(messages)")}
        assert "session_topics" in tables
        assert "topic_id" in columns
    finally:
        store.close()


def test_parse_and_conservative_topic_matching():
    assert parse_topic_signal("answer\nTOPIC: Git Merge") == "Git Merge"
    assert parse_topic_signal("TOPIC:\n") is None
    assert parse_topic_signal("TOPIC: old\nbody\nTOPIC: final") == "final"
    topics = [{"id": 1, "title": "git"}, {"id": 2, "title": "cooking"}]
    git_merge = match_existing_topic("git-merge", topics)
    git_exact = match_existing_topic("GIT", topics)
    assert git_merge is not None and git_merge["id"] == 1
    assert git_exact is not None and git_exact["id"] == 1
    assert match_existing_topic("deployment", topics) is None
    specific = match_existing_topic(
        "git-rebase", [{"id": 1, "title": "git"}, {"id": 2, "title": "git-rebase"}]
    )
    assert specific is not None and specific["id"] == 2


def test_initialize_respects_session_override_and_refresh(db):
    db.sessions.patch_model_config("session", {TOPIC_SESSION_CONFIG_KEY: False})
    agent = _agent(db)
    initialize_topic_segmentation(
        agent, {"session": {"topic_segmentation": {"enabled": True}}}
    )
    assert agent._topic_segmentation_enabled is False
    assert agent._session_init_model_config[TOPIC_SESSION_CONFIG_KEY] is False

    db.sessions.patch_model_config("session", {TOPIC_SESSION_CONFIG_KEY: True})
    refresh_topic_segmentation(agent)
    assert agent._topic_segmentation_enabled is True


def test_prepare_creates_topic_adopts_legacy_rows_and_filters_history(db):
    _append(db, "session", "user", "legacy question")
    _append(db, "session", "assistant", "legacy answer")
    agent = _agent(db)
    messages = _conversations(db, "session") + [
        {"role": "user", "content": "continue legacy question"}
    ]

    rebuilt, user_idx, history = prepare_topic_turn(
        agent, messages, len(messages) - 1, "continue legacy question"
    )

    topic = db.messages.get_active_topic("session")
    assert topic is not None
    assert agent._active_topic_id == topic["id"]
    assert agent.context_compressor._active_topic_id == topic["id"]
    assert rebuilt[user_idx]["_topic_id"] == topic["id"]
    assert [row["content"] for row in history] == ["legacy question", "legacy answer"]
    assert all(row["_topic_id"] == topic["id"] for row in history)


def test_process_retags_only_current_turn_and_next_turn_loads_selected_topic(db):
    first = db.messages.ensure_topic("session", "git")
    _append(db, "session", "user", "old git", topic_id=first["id"])
    _append(db, "session", "assistant", "old answer", topic_id=first["id"])
    current_id = _append(db, "session", "user", "make ramen", topic_id=first["id"])
    prefix = _conversations(db, "session", topic_id=first["id"])[:-1]
    current = {
        "role": "user", "content": "make ramen", "_row_id": int(current_id),
        "_topic_id": first["id"],
    }
    assistant = {"role": "assistant", "content": "Boil water.\nTOPIC: cooking"}
    messages = [*prefix, current, assistant]
    agent = _agent(db)
    agent._active_topic_id = first["id"]
    agent._persist_user_message_idx = len(prefix)

    process_turn_topic(agent, messages, assistant["content"])
    _append(db, "session", "assistant", assistant["content"],
            topic_id=int(assistant["_topic_id"]))

    cooking = db.messages.get_active_topic("session")
    assert cooking and cooking["title"] == "cooking"
    assert agent._active_topic_id == cooking["id"]
    assert messages[len(prefix)]["_topic_id"] == cooking["id"]
    assert [m["content"] for m in _conversations(
        db, "session", include_row_ids=False, topic_id=first["id"]
    )] == ["old git", "old answer"]
    assert [m["content"] for m in _conversations(
        db, "session", include_row_ids=False, topic_id=cooking["id"]
    )] == ["make ramen", "Boil water.\nTOPIC: cooking"]


def test_invalid_switch_is_atomic_and_title_is_untouched(db):
    topic = db.messages.ensure_topic("session", "git")
    db.sessions.set_title("session", "User chosen title")

    try:
        db.messages.activate_topic("session", topic_id=999999)
        raised = False
    except LookupError:
        raised = True
    assert raised
    active = db.messages.get_active_topic("session")
    assert active is not None and active["id"] == topic["id"]
    db.messages.activate_topic("session", title="cooking")
    assert db.sessions.get_title("session") == "User chosen title"


def test_topic_scoped_compaction_preserves_other_topic_rows_and_counters(db):
    from persistence.conversation.messages import NewMessage

    git = db.messages.ensure_topic("session", "git")
    _append(db, "session", "user", "git q", topic_id=git["id"])
    _append(db, "session", "assistant", "git a", topic_id=git["id"])
    cooking = db.messages.activate_topic("session", title="cooking")
    cooking_id = int(cooking["id"])
    _append(db, "session", "user", "cook q", topic_id=cooking_id)
    _append(db, "session", "assistant", "cook a", topic_id=cooking_id)

    result = db.messages.compact(
        "session", [NewMessage(role="user", content="git summary")],
        topic_id=git["id"])

    assert result.active_count == 3
    assert [m["content"] for m in _conversations(
        db, "session", include_row_ids=False, topic_id=git["id"]
    )] == ["git summary"]
    assert [m["content"] for m in _conversations(
        db, "session", include_row_ids=False, topic_id=cooking_id
    )] == ["cook q", "cook a"]
    session = db.sessions.get("session")
    assert session is not None and int(session.message_count) == 3


def test_topic_scoped_compaction_combines_held_coverage_with_topic_isolation(db):
    from persistence.conversation.messages import HeldCoverage, HeldMessage, NewMessage

    git = db.messages.ensure_topic("session", "git")
    git_shared_id = _append(db, "session", "user", "shared", topic_id=git["id"])
    _append(db, "session", "assistant", "unseen git", topic_id=git["id"])
    git_held_id = _append(db, "session", "user", "held git", topic_id=git["id"])
    cooking = db.messages.activate_topic("session", title="cooking")
    cooking_id = int(cooking["id"])
    _append(db, "session", "user", "shared", topic_id=cooking_id)

    result = db.messages.compact(
        "session", [NewMessage(role="user", content="git summary")],
        watermark=db.messages.active_watermark("session"),
        coverage=HeldCoverage(
            covered_ids=(git_held_id,),
            unresolved=(HeldMessage(
                role="user", content="shared", row_id=int(git_shared_id),
                persisted=True),)),
        topic_id=git["id"])

    assert result.active_count == 3
    assert [m["content"] for m in _conversations(
        db, "session", include_row_ids=False, topic_id=git["id"]
    )] == ["git summary", "unseen git"]
    assert [m["content"] for m in _conversations(
        db, "session", include_row_ids=False, topic_id=cooking_id
    )] == ["shared"]
    session = db.sessions.get("session")
    assert session is not None and int(session.message_count) == 3


def test_topics_follow_compression_lineage(db):
    topic = db.messages.ensure_topic("session", "git")
    db.sessions.end("session", "compression")
    from tests.fixtures.storage_seed import seed_session

    seed_session(db, "continuation", "test", parent_session_id="session")
    _append(db, "continuation", "user", "continued", topic_id=topic["id"])

    active = db.messages.get_active_topic("continuation")
    assert active is not None and active["id"] == topic["id"]
    assert [m["content"] for m in _conversations(
        db, "continuation", include_row_ids=False, include_lineage=True,
        topic_id=topic["id"]
    )] == ["continued"]


def test_deleting_session_removes_unreferenced_topics(db):
    db.messages.ensure_topic("session", "git")

    removed = db.sessions.delete("session", media_root=str(tmp_of(db)))
    with sqlite3.connect(str(_db_path(db))) as conn:
        assert conn.execute("SELECT COUNT(*) FROM session_topics").fetchone()[0] == 0
    assert removed


def test_deleting_compression_root_rehomes_topics_to_surviving_child(db):
    topic = db.messages.ensure_topic("session", "git")
    db.sessions.end("session", "compression")
    from tests.fixtures.storage_seed import seed_session

    seed_session(db, "continuation", "test", parent_session_id="session")
    _append(db, "continuation", "user", "continued", topic_id=topic["id"])

    db.sessions.delete("session", media_root=str(tmp_of(db)))
    active = db.messages.get_active_topic("continuation")
    assert active is not None and active["id"] == topic["id"]


def test_empty_session_cleanup_removes_topic_metadata(db):
    db.messages.ensure_topic("session", "unused")
    db.sessions.end("session", "done")

    removed = db.sessions.delete_if_empty("session", media_root=str(tmp_of(db)))
    with sqlite3.connect(str(_db_path(db))) as conn:
        assert conn.execute("SELECT COUNT(*) FROM session_topics").fetchone()[0] == 0
    assert removed


def test_cross_profile_move_remaps_topic_ids(tmp_path: Path):
    import persistence_assembly
    from tests.fixtures.storage_seed import seed_session

    source = persistence_assembly.open_persistence(
        persistence_assembly.profile_scope(home=tmp_path / "s"), eager=True)
    target = persistence_assembly.open_persistence(
        persistence_assembly.profile_scope(home=tmp_path / "t"), eager=True)
    source_repair = persistence_assembly.open_profile_repair(
        persistence_assembly.profile_scope(home=tmp_path / "s"), read_only=False)
    target_repair = persistence_assembly.open_profile_repair(
        persistence_assembly.profile_scope(home=tmp_path / "t"), read_only=False)
    try:
        seed_session(source, "moved", "test")
        topic = source.messages.ensure_topic("moved", "git")
        _append(source, "moved", "user", "status", topic_id=topic["id"])
        payload = source_repair.export_session_for_move("moved")
        assert payload is not None and payload["topics"]

        seed_session(target, "resident", "test")
        resident = target.messages.ensure_topic("resident", "unrelated")
        assert target_repair.import_moved_session(payload, profile_name="default") == "imported"

        active = target.messages.get_active_topic("moved")
        messages = _conversations(target, "moved")
        assert active is not None and active["title"] == "git"
        assert active["id"] != resident["id"]
        assert messages[0]["_topic_id"] == active["id"]
    finally:
        source.close()
        target.close()


def test_prompt_context_is_user_tail_only(db):
    db.messages.ensure_topic("session", "git")
    agent = _agent(db)
    agent._active_topic_id = db.messages.get_active_topic("session")["id"]

    merged = merge_topic_prompt_context("plugin note", agent)

    assert merged.startswith("plugin note\n\n[SESSION TOPICS")
    assert "TOPIC: <short-name>" in merged


def _db_path(store) -> Path:
    return Path(str(store.scope.hermes_home_key)) / "state.db"


def tmp_of(store) -> Path:
    return Path(str(store.scope.hermes_home_key))


def test_retract_topic_turn_messages_checks_exact_session_ids(db):
    from tests.fixtures.storage_seed import seed_session

    seed_session(db, "other", "test")
    kept = _append(db, "session", "user", "keep")
    removable = _append(db, "session", "assistant", "remove")
    foreign = _append(db, "other", "user", "foreign")
    with pytest.raises(LookupError):
        db.messages.retract_turn_messages("session", [removable, foreign])
    assert [row["content"] for row in _conversations(
        db, "session", include_row_ids=False)] == ["keep", "remove"]
    assert db.messages.retract_turn_messages("session", [removable]) == 1
    assert [row["content"] for row in _conversations(
        db, "session", include_row_ids=False)] == ["keep"]
    assert [row["content"] for row in _conversations(
        db, "other", include_row_ids=False)] == ["foreign"]
    assert kept != removable != foreign


def test_indeterminate_retraction_blocks_reused_enabled_agent_only(db):
    agent = _agent(db)
    agent._pending_topic_retraction = {"session_id": "session", "message_ids": [42]}
    messages = [{"role": "user", "content": "new turn"}]
    with pytest.raises(TopicSegmentationRuntimeError):
        prepare_topic_turn(agent, messages, 0, "new turn")
    agent._topic_segmentation_enabled = False
    assert prepare_topic_turn(agent, messages, 0, "new turn")[0] is messages


@pytest.mark.parametrize("retraction_fails", [False, True])
def test_sqlite_finalizer_rejects_failed_topic_switch_and_reopen(tmp_path: Path, retraction_fails: bool):
    """A failed selected-topic transition cannot publish even if retraction also fails."""
    from run_agent import AIAgent

    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    store = open_persistence(profile_scope(home=tmp_path), eager=True)
    seed_session(store, "sqlite-topic-failure", "test")
    candidate = "Candidate must not be published.\nTOPIC: cooking"
    session_id = "sqlite-topic-failure"
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("hermes_cli.config.load_config_readonly", return_value={"session": {"topic_segmentation": {"enabled": True}}}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890", base_url="http://127.0.0.1/offline",
            model="oracle/model", quiet_mode=True, skip_context_files=True,
            skip_memory=True, session_id=session_id, persistence=store,
        )
    agent.client = MagicMock()
    agent.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=candidate, tool_calls=None), finish_reason="stop")],
        model="oracle/model", usage=None,
    )
    # Exercise the real facade's delta callback while the provider is answering.
    streamed = []
    agent.stream_delta_callback = streamed.append
    original_create = agent.client.chat.completions.create.return_value
    def create_with_delta(**kwargs):
        agent._fire_stream_delta(candidate)
        # A mid-turn persistence call must not save an unclassified interim
        # assistant row even if the later exact-id retraction is unavailable.
        agent._session_messages.append({"role": "assistant", "content": "unclassified interim"})
        agent._flush_messages_to_session_db(agent._session_messages)
        return original_create
    agent.client.chat.completions.create.side_effect = create_with_delta
    hook_events = []
    agent._cached_system_prompt = "You are helpful."
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent.skip_background_review = True
    assert agent._topic_segmentation_enabled is True
    with (
        patch.object(store.messages, "activate_topic", side_effect=RuntimeError("sensitive-source-id")),
        patch("agent.turn_finalizer._invoke_hook_safely", side_effect=lambda name, *a, **kw: hook_events.append(name) or []),
        patch.object(
            store.messages, "retract_turn_messages",
            side_effect=RuntimeError("sensitive-retraction-id"),
        ) if retraction_fails else patch.object(
            store.messages, "retract_turn_messages", wraps=store.messages.retract_turn_messages,
        ),
    ):
        result = agent.run_conversation("How do I brew tea?")
    assert result["completed"] is False and result["failed"] is True
    assert result["failure_reason"] == (
        "topic_segmentation_retraction_indeterminate" if retraction_fails
        else "topic_segmentation_runtime_failed"
    )
    assert result.get("durable_quarantine_indeterminate") is (True if retraction_fails else None)
    assert result["final_response"] is None
    assert candidate not in repr(result)
    assert streamed == []
    assert "transform_llm_output" not in hook_events
    assert "post_llm_call" not in hook_events
    assert "sensitive-source-id" not in repr(result)
    assert "sensitive-retraction-id" not in repr(result)
    store.close()
    reopened = open_persistence(profile_scope(home=tmp_path), eager=True)
    try:
        durable = _conversations(reopened, session_id, include_row_ids=False)
        assert all(row.get("content") != candidate for row in durable)
        assert all(row.get("content") != "unclassified interim" for row in durable)
        if not retraction_fails:
            assert durable == []
            active = reopened.messages.get_active_topic(session_id)
            assert active is not None and active["title"] != "cooking"
    finally:
        reopened.close()


@pytest.mark.parametrize("post_fails", [False, True])
def test_sqlite_selected_topic_publishes_only_after_transition_and_transform(tmp_path: Path, post_fails: bool):
    from run_agent import AIAgent

    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    store = open_persistence(profile_scope(home=tmp_path), eager=True)
    seed_session(store, "selected-success", "test")
    observer = open_persistence(profile_scope(home=tmp_path), eager=True)
    candidate = "Raw response.\nTOPIC: cooking"
    transformed = "Edited response.\nTOPIC: cooking"
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("hermes_cli.config.load_config_readonly", return_value={"session": {"topic_segmentation": {"enabled": True}}}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(api_key="test-key-1234567890", base_url="http://127.0.0.1/offline",
                        model="oracle/model", quiet_mode=True, skip_context_files=True,
                        skip_memory=True, session_id="selected-success", persistence=store)
    agent.client = MagicMock()
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=candidate, tool_calls=None), finish_reason="stop")],
        model="oracle/model", usage=None)
    events = []
    def stream_callback(text):
        # A callback is publication: inspect the separate SQLite reader at that instant.
        assert [row["content"] for row in _conversations(
            observer, "selected-success", include_row_ids=False)][-1] == transformed
        events.append(("stream", text))
    agent.stream_delta_callback = stream_callback
    def create(**kwargs):
        agent._fire_stream_delta(candidate)
        assert events == []
        return response
    agent.client.chat.completions.create.side_effect = create
    agent._cached_system_prompt = "You are helpful."
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent.skip_background_review = True
    original_activate = store.messages.activate_topic
    def activate(*args, **kwargs):
        assert events == []
        selected = original_activate(*args, **kwargs)
        events.append(("activated", selected["id"]))
        return selected
    def hooks(name, *args, **kwargs):
        if name == "transform_llm_output":
            assert events[0][0] == "activated"
            events.append(("transform", kwargs["response_text"]))
            return [transformed]
        if name == "post_llm_call":
            assert events[-1] == ("stream", transformed)
            assert [row["content"] for row in _conversations(
                observer, "selected-success", include_row_ids=False)][-1] == transformed
            events.append(("post", kwargs["assistant_response"]))
            if post_fails:
                raise RuntimeError("sensitive-post-hook-fault")
        return []
    # Patch the inner lifecycle seam (as the original test did): the real
    # _invoke_hook_safely wrapper must stay in place so the post_fails fault
    # is caught exactly as production catches a failing plugin hook.
    with (patch.object(store.messages, "activate_topic", side_effect=activate),
          patch("hermes_cli.lifecycle.invoke_hook", side_effect=hooks)):
        result = agent.run_conversation("Make ramen")
    assert result["completed"] is True and result["failed"] is False
    assert "sensitive-post-hook-fault" not in repr(result)
    assert result["response_transformed"] is True
    assert result["final_response"] == transformed
    assert events == [("activated", store.messages.get_active_topic("selected-success")["id"]),
                      ("transform", candidate), ("stream", transformed), ("post", transformed)]
    assert [row["content"] for row in _conversations(
        store, "selected-success", include_row_ids=False)][-1] == transformed
    observer.close()
    store.close()
    reopened = open_persistence(profile_scope(home=tmp_path), eager=True)
    try:
        assert [row["content"] for row in _conversations(
            reopened, "selected-success", include_row_ids=False)][-1] == transformed
    finally:
        reopened.close()


def test_sqlite_selected_topic_append_failure_does_not_publish(tmp_path: Path):
    """Selection alone cannot publish an answer the second DB connection cannot read."""
    from run_agent import AIAgent

    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    store = open_persistence(profile_scope(home=tmp_path), eager=True)
    seed_session(store, "selected-append-failure", "test")
    observer = open_persistence(profile_scope(home=tmp_path), eager=True)
    session_id = "selected-append-failure"
    candidate = "Secret final answer.\nTOPIC: cooking"
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("hermes_cli.config.load_config_readonly", return_value={"session": {"topic_segmentation": {"enabled": True}}}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(api_key="test-key-1234567890", base_url="http://127.0.0.1/offline",
                        model="oracle/model", quiet_mode=True, skip_context_files=True,
                        skip_memory=True, session_id=session_id, persistence=store)
    agent.client = MagicMock()
    agent.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=candidate, tool_calls=None), finish_reason="stop")],
        model="oracle/model", usage=None,
    )
    agent._cached_system_prompt = "You are helpful."
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent.skip_background_review = True
    streams, hooks, selections = [], [], []
    agent.stream_delta_callback = streams.append
    original_activate = store.messages.activate_topic
    original_append = store.messages.append_batch

    def activate(*args, **kwargs):
        selected = original_activate(*args, **kwargs)
        selections.append(selected["id"])
        return selected

    def append(*args, **kwargs):
        # New-base seam: append_batch(session_id, [NewMessage...]) — dataclass rows.
        if any(row.role == "assistant" for row in args[1]):
            assert selections, "failure must occur after durable topic selection"
            assert [row["content"] for row in _conversations(
                observer, session_id, include_row_ids=False)] == ["Make ramen"]
            raise sqlite3.OperationalError("sensitive-append-failure")
        return original_append(*args, **kwargs)

    try:
        with (
            patch.object(store.messages, "activate_topic", side_effect=activate),
            patch.object(store.messages, "append_batch", side_effect=append),
            patch("agent.turn_finalizer._invoke_hook_safely", side_effect=lambda name, *a, **kw: hooks.append(name) or []),
        ):
            result = agent.run_conversation("Make ramen")
        assert len(selections) == 1
        assert result["failed"] is True and result["completed"] is False
        assert result["turn_exit_reason"] == "session_persistence_failed"
        assert result["failure_reason"].startswith("session_persistence_failed:")
        assert result.get("error")
        assert candidate not in repr(result)
        assert "sensitive-append-failure" not in repr(result)
        assert result["messages"][0]["role"] == "user"
        assert result["messages"][0]["content"] == "Make ramen"
        assert all(row["content"] != candidate for row in result["messages"])
        assert result["messages"][0]["_db_persisted"] is True
        assert type(result["messages"][0]["_row_id"]) is int
        assert streams == []
        assert "post_llm_call" not in hooks
        # Selection commits the accepted question; failed answer append leaves it pending.
        assert [row["content"] for row in _conversations(
            observer, session_id, include_row_ids=False)] == ["Make ramen"]
        assert observer.messages.get_active_topic(session_id)["id"] == selections[0]
    finally:
        observer.close()
        store.close()
    reopened = open_persistence(profile_scope(home=tmp_path), eager=True)
    try:
        assert [row["content"] for row in _conversations(
            reopened, session_id, include_row_ids=False)] == ["Make ramen"]
    finally:
        reopened.close()


def test_indeterminate_retraction_blocks_reused_enabled_agent_only(db):
    agent = _agent(db)
    agent._pending_topic_retraction = {"session_id": "session", "message_ids": [42]}
    messages = [{"role": "user", "content": "new turn"}]
    with pytest.raises(TopicSegmentationRuntimeError):
        prepare_topic_turn(agent, messages, 0, "new turn")
    agent._topic_segmentation_enabled = False
    assert prepare_topic_turn(agent, messages, 0, "new turn")[0] is messages


def test_suppressed_tool_stream_cannot_bypass_selected_topic_fence():
    from agent.chat_completion_helpers import _StreamingCall

    delivered = []
    fake_agent = SimpleNamespace(
        _topic_segmentation_enabled=True,
        stream_delta_callback=delivered.append,
        _record_streamed_assistant_text=delivered.append,
    )
    stream = SimpleNamespace(agent=fake_agent, _quiet=lambda callback: callback())
    _StreamingCall._route_suppressed_text(stream, "raw candidate")
    assert delivered == []
    fake_agent._topic_segmentation_enabled = False
    _StreamingCall._route_suppressed_text(stream, "ordinary progress")
    assert delivered == ["ordinary progress", "ordinary progress"]


def test_buffered_topic_stream_is_not_counted_as_preview():
    from agent.stream_delivery import StreamDeliveryMixin

    stream = object.__new__(StreamDeliveryMixin)
    stream._topic_segmentation_enabled = True
    stream._streamed_assistant_text_parts = ["unpublished"]
    stream._strip_think_blocks = lambda text: text
    assert stream._interim_content_was_streamed("unpublished") is False
    stream._topic_segmentation_enabled = False
    assert stream._interim_content_was_streamed("unpublished") is True


def test_selected_topic_terminal_partial_never_returns_candidate(db):
    from agent.turn_truncation import _Trunc

    topic = db.messages.ensure_topic("session", "existing")
    row_id = _append(db, "session", "user", "question", topic_id=topic["id"])
    messages = [{"role": "user", "content": "question", "_row_id": row_id,
                 "_db_persisted": True, "_topic_id": topic["id"]},
                {"role": "assistant", "content": "unfinished secret"}]
    agent = _agent(db)
    agent._persist_user_message_idx = 0
    agent._cleanup_task_resources = lambda *args: None
    truncated = _Trunc(
        messages=messages, length_continue_retries=0, truncated_response_parts=[],
        truncated_tool_call_retries=0, retry_count=0, compression_attempts=0,
        agent=agent, response=None, finish_reason="length", conversation_history=[],
        api_call_count=1, effective_task_id="test", current_turn_user_idx=0,
    )
    with patch.object(db.messages, "retract_turn_messages", side_effect=RuntimeError("offline")):
        verdict = truncated.end_turn("unfinished secret")
    assert verdict.result["final_response"] is None
    assert verdict.result["failure_reason"] == "topic_segmentation_retraction_indeterminate"
    assert all(row["content"] != "unfinished secret" for row in _conversations(
        db, "session", include_row_ids=False))
