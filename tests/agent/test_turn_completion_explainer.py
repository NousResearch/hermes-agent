"""Tests for the end-of-turn completion explainer (#34452).

When a turn ends abnormally after tools (empty content after retries, a
partial/truncated stream, exhausted retries, or an iteration/budget limit)
the user should get a single user-visible explanation of why the reply
stopped instead of a blank or fragmentary response box.  Normal short
replies (e.g. ``Done.``) must stay quiet.

These tests exercise:
  1. ``_format_turn_completion_explanation`` — the pure reason→message map.
  2. ``_turn_completion_explainer_enabled`` — the env/config seam.
  3. An end-to-end ``run_conversation`` turn that exhausts empty-response
     retries and verifies the explanation reaches ``final_response``.

All assertions work under the mocked OpenAI SDK used elsewhere in this
suite (we patch ``agent.process_bootstrap.OpenAI`` and drive ``agent.client``), so they
pass identically in CI and locally.
"""

import os
import pytest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from run_agent import AIAgent


# --------------------------------------------------------------------------
# Fixtures (mirrors tests/agent/test_tool_call_guardrail_runtime.py)
# --------------------------------------------------------------------------
def _mock_response(content="Hello", finish_reason="stop", tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


def _make_agent(max_iterations: int = 10, config: dict | None = None) -> AIAgent:
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("hermes_cli.config.load_config", return_value=config or {}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            max_iterations=max_iterations,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    # No fallback chain so empty responses exhaust deterministically.
    agent._fallback_chain = []
    return agent


# --------------------------------------------------------------------------
# 1. Pure formatter
# --------------------------------------------------------------------------
def test_explanation_quiet_for_normal_text_response():
    """A healthy text_response exit must NOT produce any explanation."""
    out = AIAgent._format_turn_completion_explanation(
        "text_response(finish_reason=stop)"
    )
    assert out == ""


def test_explanation_quiet_for_empty_reason():
    assert AIAgent._format_turn_completion_explanation("") == ""
    assert AIAgent._format_turn_completion_explanation("unknown") == ""
    # guardrail_halt surfaces its own message; explainer stays out of the way.
    assert AIAgent._format_turn_completion_explanation("guardrail_halt") == ""






def test_explanation_for_max_iterations_reached_prefix_match():
    """``max_iterations_reached(...)`` carries a parenthetical suffix."""
    out = AIAgent._format_turn_completion_explanation(
        "max_iterations_reached(10/10)"
    )
    assert "iteration" in out.lower()






# --------------------------------------------------------------------------
# 1b. Cause-aware session-persistence wording
# --------------------------------------------------------------------------
def test_explanation_persistence_locked_cause_says_busy_not_disk():
    """Write-lock contention must NOT be misdiagnosed as a disk problem."""
    out = AIAgent._format_turn_completion_explanation(
        "session_persistence_failed", "locked"
    )
    lower = out.lower()
    assert "busy" in lower
    assert "disk" not in lower
    assert "permission" not in lower


def test_explanation_persistence_compression_cause_is_specific():
    out = AIAgent._format_turn_completion_explanation(
        "session_persistence_failed", "compression"
    )
    lower = out.lower()
    assert "compression" in lower
    assert "database" not in lower
    assert "disk" not in lower


def test_explanation_persistence_turn_lease_cause_is_specific():
    out = AIAgent._format_turn_completion_explanation(
        "session_persistence_failed", "turn_lease"
    )
    lower = out.lower()
    assert "took over" in lower
    assert "not saved" in lower
    assert "disk" not in lower
    assert "compression" not in lower
    assert "hermes doctor" not in lower


def test_explanation_persistence_disk_cause_keeps_disk_wording():
    out = AIAgent._format_turn_completion_explanation(
        "session_persistence_failed", "disk"
    )
    lower = out.lower()
    assert "disk" in lower
    assert "free some space" in lower or "disk space" in lower


def test_explanation_persistence_corrupt_cause_never_says_free_space():
    """Structural corruption must point at the repair path, not disk space
    (the #77386-family misdiagnosis: 'database disk image is malformed'
    rendered as 'this is often a full disk')."""
    out = AIAgent._format_turn_completion_explanation(
        "session_persistence_failed", "corrupt"
    )
    lower = out.lower()
    assert "corrupt" in lower
    assert "hermes doctor" in lower
    assert "free some space" not in lower
    assert "full disk" not in lower


def test_explanation_persistence_corrupt_backups_dir_follows_hermes_home(monkeypatch, tmp_path):
    """Step 3 must name the backups dir under the ACTIVE home, not ~/.hermes (#104250).

    Pre-update backups live at ``<hermes_root>/backups`` (``hermes_cli/backup.py``), so a
    custom-HERMES_HOME deployment told to restore from ``~/.hermes/backups/`` is misdirected
    mid data-loss incident: that directory may not exist at all, or may hold an unrelated
    install's backups.
    """
    custom_home = tmp_path / "custom-hermes-home"
    monkeypatch.setenv("HERMES_HOME", str(custom_home / "profiles" / "research"))
    out = AIAgent._format_turn_completion_explanation(
        "session_persistence_failed", "corrupt"
    )
    assert f"{custom_home / 'backups'}" in out
    assert "~/.hermes/backups" not in out
    assert "{backups_dir}" not in out


def test_explanation_persistence_fts_index_never_advises_recovery():
    """#97794: an FTS-scoped failure must never send the user down the recover /
    restore-backup path on a healthy file, and must not claim the transcript was lost."""
    out = AIAgent._format_turn_completion_explanation(
        "session_persistence_failed", "fts_index"
    )
    lower = out.lower()
    assert out.strip() != ""
    assert "sessions recover" not in lower
    assert ".recover" not in lower
    # Negative advice ("do not ... restore a backup") is fine; instructions are not.
    assert "recovery options" not in lower
    assert "restore from a backup" not in lower and "backups/" not in lower
    assert "would have been lost" not in lower
    assert "free" not in lower  # never disk-space advice
    assert "hermes doctor" in lower


def test_explanation_persistence_replaced_cause_forbids_inplace_repair():
    out = AIAgent._format_turn_completion_explanation(
        "session_persistence_failed", "replaced"
    )
    lower = out.lower()
    assert "replaced" in lower
    assert "doctor --fix" in lower or "in-place" in lower
    assert "free some space" not in lower
    assert "full disk" not in lower


def test_deleted_wal_cause_is_plain_first_steps_not_a_forensic_runbook():
    """The WAL-generation runbook lives in the store's logger.error; the chat reply
    gives the two steps a user can take (stop, doctor) and points at the log."""
    from persistence.sqlite._state.errors import PERSISTENCE_ERROR_CAUSES

    out = AIAgent._format_turn_completion_explanation(
        "session_persistence_failed", "deleted_wal"
    ).lower()
    assert "deleted_wal" in PERSISTENCE_ERROR_CAUSES
    assert "hermes gateway stop" in out and "hermes doctor" in out
    for jargon in ("manifest", "state.db-wal", "sidecar", "header_only", "--inspect-only", "generation"):
        assert jargon not in out, jargon
    assert "~/.hermes" not in out  # display_hermes_home(), never a hardcoded path


@pytest.mark.parametrize("cause", ["replaced", "deleted_wal", "unknown"])
def test_persistence_commands_are_pinned_to_the_failing_profile(monkeypatch, tmp_path, cause):
    """Every copy-pasteable ``hermes`` command in a persistence explanation names the profile
    whose store failed — a multi-profile backend serves sessions whose state.db is not the
    process default, and a bare ``hermes`` follows the sticky active_profile (#105887). The
    corrupt/fts_index causes already did this; replaced/deleted_wal/default did not."""
    from hermes_constants import profile_cli_selector

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes" / "profiles" / "research"))
    selector = profile_cli_selector()
    assert selector.strip(), "fixture must resolve to a named profile"
    out = AIAgent._format_turn_completion_explanation("session_persistence_failed", cause)
    assert "{profile_arg}" not in out
    assert f"`hermes {selector}doctor" in out
    assert "`hermes doctor" not in out and "`hermes gateway" not in out


def test_explanation_persistence_unknown_cause_is_neutral():
    """None/'unknown' cause must not claim disk-full — point at diagnostics."""
    for cause in (None, "unknown"):
        out = AIAgent._format_turn_completion_explanation(
            "session_persistence_failed", cause
        )
        lower = out.lower()
        assert out.strip() != ""
        assert "disk space" not in lower
        assert "full disk" not in lower
        assert "hermes doctor" in lower
        assert "again" in lower


def test_explanation_persistence_owner_unavailable_names_the_owner_not_the_disk():
    """The owner-wire-loss cause must render its own text (t_0b7dcbe7): the death
    is the owning gateway restarting or crashing, the storage is healthy, and the
    dispatcher retries/requeues the run. It must never fall back to the default
    explainer, whose "the drive is out of room ... run doctor" prose sent
    investigators chasing a disk that was never full."""
    out = AIAgent._format_turn_completion_explanation(
        "session_persistence_failed", "owner_unavailable"
    )
    lower = out.lower()
    assert out.strip() != ""
    assert out != AIAgent._format_turn_completion_explanation(
        "session_persistence_failed", "unknown"
    ), "owner_unavailable must not share the default explainer"
    assert "gateway" in lower  # names the owner that went away
    assert "healthy" in lower  # storage is fine — no repair hunt
    assert "requeue" in lower or "retr" in lower  # the dispatcher retries it
    for disk_blame in ("room", "space", "disk", "free", "doctor"):
        assert disk_blame not in lower, disk_blame
    assert "another hermes process" not in lower


def test_explanation_persistence_one_arg_backward_compat():
    """Existing one-arg callers must keep working (optional second param)."""
    out = AIAgent._format_turn_completion_explanation("session_persistence_failed")
    assert out.strip() != ""
    assert "hermes doctor" in out.lower()


def test_explanation_cause_ignored_for_other_reasons():
    """The cause parameter must not perturb non-persistence reasons."""
    assert (
        AIAgent._format_turn_completion_explanation(
            "text_response(finish_reason=stop)", "locked"
        )
        == ""
    )
    out = AIAgent._format_turn_completion_explanation(
        "max_iterations_reached(10/10)", "locked"
    )
    assert "iteration" in out.lower()


# --------------------------------------------------------------------------
# 1c. classify_persistence_error — the pure cause classifier
# --------------------------------------------------------------------------
def test_classify_persistence_error_categories():
    import sqlite3

    from persistence.sqlite._state.errors import classify_persistence_error

    assert classify_persistence_error(
        sqlite3.OperationalError("database is locked")
    ) == "locked"
    assert classify_persistence_error("SQLITE_BUSY: busy") == "locked"
    assert classify_persistence_error(
        sqlite3.OperationalError("database or disk is full")
    ) == "disk"
    assert classify_persistence_error("attempt to write a readonly database") == "disk"
    assert classify_persistence_error("read-only file system") == "disk"
    assert classify_persistence_error("no space left on device") == "disk"
    assert classify_persistence_error("disk I/O error") == "disk"
    assert classify_persistence_error("something else entirely") == "unknown"
    assert classify_persistence_error(None) == "unknown"
    assert classify_persistence_error("") == "unknown"


def test_classify_persistence_error_corruption_beats_disk_bucket():
    """'database disk image is malformed' contains the word 'disk', so
    without an explicit corruption bucket it classified as 'disk' and the
    user was told to free space for a structurally damaged file (#77386
    comment thread, v0.20.0 malformed-DB incident)."""
    import sqlite3

    from persistence.sqlite._state.errors import classify_persistence_error

    assert classify_persistence_error(
        sqlite3.DatabaseError("database disk image is malformed")
    ) == "corrupt"
    assert classify_persistence_error(
        "database disk image is malformed"
    ) == "corrupt"
    assert classify_persistence_error(
        sqlite3.DatabaseError("file is not a database")
    ) == "corrupt"
    assert classify_persistence_error("malformed database schema") == "corrupt"
    # Genuine disk-space failures must keep classifying as 'disk'.
    assert classify_persistence_error("database or disk is full") == "disk"
    assert classify_persistence_error("disk I/O error") == "disk"


def test_classify_persistence_error_reuses_disk_full_markers():
    """The disk bucket delegates to is_disk_full_error, so
    every marker that helper recognizes (ENOSPC, 'not enough space', ...)
    must classify as 'disk' — the two classifiers can never drift apart."""
    import errno

    from persistence.sqlite._state.errors import classify_persistence_error

    assert classify_persistence_error("ENOSPC writing state.db") == "disk"
    assert classify_persistence_error(
        "There is not enough space on the disk"
    ) == "disk"
    assert classify_persistence_error(
        OSError(errno.ENOSPC, "No space left on device")
    ) == "disk"


def test_classify_persistence_error_compression_busy_is_distinct():
    """A live compression lease refusing the write is contention, not
    storage damage — but its message contains neither 'locked' nor 'busy',
    so it must classify by exception type (and by phrase for RPC-wrapped
    strings). This is the exact failure mode of issue #81227."""
    from persistence.sqlite._state.errors import (
        CompressionSessionBusyError, SessionCompressionInProgressError, classify_persistence_error,
    )

    assert classify_persistence_error(
        SessionCompressionInProgressError(
            "Session 'abc' is being compressed by another writer"
        )
    ) == "compression"
    assert classify_persistence_error(
        CompressionSessionBusyError("Compression lease lost before publication: abc")
    ) == "compression"
    # RPC-wrapped string forms (exception type lost in transit).
    assert classify_persistence_error(
        "Session 'abc' is being compressed by another writer"
    ) == "compression"
    assert classify_persistence_error(
        "Compression lease lost before publication: abc"
    ) == "compression"


def test_classify_persistence_error_turn_lease_lost_is_distinct():
    from persistence.sqlite._state.errors import SessionTurnLeaseLostError, classify_persistence_error

    assert classify_persistence_error(
        SessionTurnLeaseLostError(
            "Session turn lease lost; refusing transcript write for 'abc'"
        )
    ) == "turn_lease"
    assert classify_persistence_error(
        "Session turn lease lost; refusing transcript write for 'abc'"
    ) == "turn_lease"


def test_classify_persistence_error_owner_wire_loss_is_its_own_cause():
    """An owner-wire-loss death must classify as 'owner_unavailable', never fall
    through to 'unknown' (t_0b7dcbe7). The 2026-12-12 gateway-restart deaths
    (runs 3144/3145/3152/3153/3173/3186/3284/3292) classified 'owner_unavailable'
    as unknown and printed the disk-blaming default explainer; investigators burned
    ~2 h and a whole disk-census card chasing an ENOSPC that did not exist.
    The machine strings ARE the taxonomy (hermes_cli/owner_wire_loss.py), so the
    agent-side exception and the bare string classify identically."""
    from agent.runtime_session_store import (
        OwnerReceiptTimeout,
        OwnerUnavailable,
        WorkerPersistenceError,
    )
    from storage_errors import classify_persistence_error

    for probe in (
        "owner_unavailable",
        "worker_receipt_timeout",
        OwnerUnavailable("owner_unavailable"),
        WorkerPersistenceError("owner_unavailable"),
        OwnerReceiptTimeout("worker_receipt_timeout"),
    ):
        assert classify_persistence_error(probe) == "owner_unavailable", probe
    # The genuine storage buckets the same scan serves stay intact.
    assert classify_persistence_error("database is locked") == "locked"
    assert classify_persistence_error("no space left on device") == "disk"


def test_persistence_error_causes_tuple_matches_classifier():
    """PERSISTENCE_ERROR_CAUSES must cover every value the classifier can
    return (consumers like cron suppression iterate it)."""
    from persistence.sqlite._state.errors import PERSISTENCE_ERROR_CAUSES, classify_persistence_error

    probes = (
        "database is locked",
        "owner_unavailable",
        "worker_receipt_timeout",
        "Session 'abc' is being compressed by another writer",
        "Session turn lease lost; refusing transcript write for 'abc'",
        "database disk image is malformed",
        'fts5: corrupt structure record for table "messages_fts"',
        "FATAL: state.db was replaced underneath the gateway",
        "FATAL: a live process holds a deleted state.db-wal or state.db-shm inode.",
        "database or disk is full",
        "something else entirely",
        None,
    )
    for probe in probes:
        assert classify_persistence_error(probe) in PERSISTENCE_ERROR_CAUSES


def test_classify_persistence_error_fts_provenance_order():
    """Result code first, prose only without one — the #96038 rule the write-repair gate
    already enforces, now shared with the classifier so there is one definition of
    "provably FTS-only" (#97794 review)."""
    import sqlite3

    from persistence.sqlite._state.errors import classify_persistence_error
    from storage_errors import SQLITE_CORRUPT_VTAB, is_fts_scoped_corruption_error
    from tests.fixtures.storage_holder import is_fts_write_corruption

    def _err(text, code=None, cls=sqlite3.DatabaseError):
        exc = cls(text)
        if code is not None:
            exc.sqlite_errorcode = code
        return exc

    # Tier 1 — a known result code decides. SQLITE_CORRUPT_VTAB is FTS-scoped even with the
    # generic text older SQLite builds emit; bare SQLITE_CORRUPT / SQLITE_NOTADB are unscoped.
    vtab = _err("database disk image is malformed", SQLITE_CORRUPT_VTAB)
    assert classify_persistence_error(vtab) == "fts_index"
    assert is_fts_write_corruption(vtab)  # same verdict as the write gate
    assert classify_persistence_error(
        _err("database disk image is malformed", sqlite3.SQLITE_CORRUPT)
    ) == "corrupt"
    assert classify_persistence_error(
        _err("file is not a database", sqlite3.SQLITE_NOTADB)
    ) == "corrupt"
    # A contradictory known code outranks FTS-looking prose (the #96038 regression shape).
    contradictory = _err(
        'fts5: corrupt structure record for table "messages_fts"',
        sqlite3.SQLITE_CONSTRAINT_TRIGGER,
        sqlite3.IntegrityError,
    )
    assert not is_fts_scoped_corruption_error(contradictory)
    assert classify_persistence_error(contradictory) != "fts_index"
    assert not is_fts_write_corruption(contradictory)

    # Tier 2 — no code (Python < 3.11, RPC-wrapped strings): the report must name a
    # messages_fts* object. Both shapes from #97794's evidence logs qualify.
    assert classify_persistence_error(
        _err('fts5: corrupt structure record for table "messages_fts"')
    ) == "fts_index"
    assert classify_persistence_error(
        'fts5: corruption found reading blob 2061584302081 from table "messages_fts"'
    ) == "fts_index"
    assert classify_persistence_error(
        'fts5: corrupt structure record for table "messages_fts_trigram"'
    ) == "fts_index"
    assert classify_persistence_error(
        "malformed inverted index for FTS5 table main.messages_fts"
    ) == "fts_index"
    # Generic markers without provenance stay conservative; fts5 text without corruption,
    # or an FTS name without a corruption marker, is not corruption at all.
    assert classify_persistence_error("database disk image is malformed") == "corrupt"
    assert classify_persistence_error('fts5: syntax error near "x"') == "unknown"
    assert classify_persistence_error("no such table: messages_fts") == "unknown"


# --------------------------------------------------------------------------
# 2. Enable/disable seam
# --------------------------------------------------------------------------
def test_explainer_enabled_by_default():
    agent = _make_agent()
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("HERMES_TURN_COMPLETION_EXPLAINER", None)
        with patch("hermes_cli.config.load_config", return_value={}):
            assert agent._turn_completion_explainer_enabled() is True


def test_explainer_disabled_via_env():
    agent = _make_agent()
    with patch.dict(
        os.environ, {"HERMES_TURN_COMPLETION_EXPLAINER": "0"}, clear=False
    ):
        assert agent._turn_completion_explainer_enabled() is False






# --------------------------------------------------------------------------
# 3. End-to-end: empty-response exhaustion surfaces the explanation
# --------------------------------------------------------------------------
def test_run_conversation_empty_exhausted_surfaces_explanation():
    """Four empty responses in a row should exhaust retries and the final
    response should be the actionable explanation, not a bare '(empty)'."""
    agent = _make_agent(max_iterations=10)
    # 4 empty responses: retries 1..3 then the terminal on the 4th.
    agent.client.chat.completions.create.side_effect = [
        _mock_response(content="", finish_reason="stop") for _ in range(8)
    ]

    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("do something")

    assert result["turn_exit_reason"] == "empty_response_exhausted"
    # The user must NOT be left with a bare sentinel; the explanation wins.
    assert result["final_response"] != "(empty)"
    assert result["final_response"].strip() != ""
    assert "No reply:" in result["final_response"]


def test_run_conversation_partial_stream_recovery_surfaces_explanation():
    """A long recovered partial stream still needs the visible footer.

    Without this, the gateway marks the turn as previewed and suppresses
    the final send, leaving messaging users with a fragment and no reason.
    """
    agent = _make_agent(max_iterations=10)
    empty_stub = _mock_response(content=None, finish_reason="stop")
    recovered = (
        "I inspected the running gateway and found that the current turn "
        "stopped after the provider stream timed out."
    )

    def _fake_api_call(_api_kwargs):
        agent._current_streamed_assistant_text = recovered
        return empty_stub

    with (
        patch.object(agent, "_interruptible_api_call", side_effect=_fake_api_call),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("do something")

    assert result["turn_exit_reason"] == "partial_stream_recovery"
    assert result["final_response"].startswith(recovered)
    assert "No reply:" in result["final_response"]
    assert result["response_previewed"] is False


def test_classify_persistence_error_quarantined_handle_is_corrupt() -> None:
    """A quarantined store raises the typed error; it stays in the corrupt bucket."""
    from persistence.sqlite._state.errors import StateDbCorruptError, classify_persistence_error

    assert classify_persistence_error(StateDbCorruptError("quarantined")) == "corrupt"


def test_abnormal_exit_names_the_store_behind_the_agents_writer_handle(tmp_path):
    """The persistence-failure explainer names the file behind the agent's writer handle."""
    from agent.turn_finalizer import _explain_abnormal_exit
    from persistence_assembly import profile_scope, store_location

    scope = profile_scope(home=tmp_path)
    agent = SimpleNamespace(
        _session_db=MagicMock(), persistence=SimpleNamespace(read_only=False, scope=scope), model="m",
        _last_persistence_error_cause="corrupt", _turn_completion_explainer_enabled=lambda: True,
        _format_turn_completion_explanation=MagicMock(return_value="EXPLAINED"),
    )
    assert _explain_abnormal_exit(agent, "", "session_persistence_failed", False, MagicMock()) == "EXPLAINED"
    assert agent._format_turn_completion_explanation.call_args.kwargs["db_path"] == store_location(scope)
    assert agent._session_db.method_calls == []
