"""A Kanban worker whose profile opted in (``kanban.background_review``) is a finite ``chat -q`` turn
that keeps automatic background review, and the one-shot exit waits for that review instead of
killing its daemon thread. Without the opt-in a Kanban worker behaves exactly as upstream."""
import threading
from types import SimpleNamespace

import pytest

from agent.background_review import load_background_review_settings
from gateway.session_finite import finite_turn_scope
from hermes_cli import cli_shutdown


@pytest.fixture(autouse=True)
def _no_safe_worker(monkeypatch):
    monkeypatch.setattr("agent.safe_worker_policy.safe_worker_enabled", lambda: False)
    # These tests exercise the opted-in path; the default-off path has its own tests below.
    monkeypatch.setattr("agent.background_review.kanban_background_review_enabled", lambda: True)


def test_finite_turn_without_kanban_env_stays_disabled(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    with finite_turn_scope(True):
        assert load_background_review_settings()[0] is False


def test_finite_turn_with_kanban_env_is_enabled(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    with finite_turn_scope(True):
        assert load_background_review_settings()[0] is True


def test_finite_kanban_turn_stays_disabled_when_the_profile_has_not_opted_in(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.setattr("agent.background_review.kanban_background_review_enabled", lambda: False)
    with finite_turn_scope(True):
        assert load_background_review_settings()[0] is False


def test_non_finite_turn_unchanged(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    with finite_turn_scope(False):
        assert load_background_review_settings()[0] is True


def _cli_with_run(run):
    agent = SimpleNamespace(_background_review_run=run, session_id="s1")
    return SimpleNamespace(agent=agent, session_id="s1")


def test_wait_is_noop_outside_kanban(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    run = SimpleNamespace(request_done=threading.Event())  # never set: would block if waited
    monkeypatch.setattr(cli_shutdown, "_KANBAN_REVIEW_WAIT_SECONDS", 5.0)
    cli_shutdown._wait_for_background_review(_cli_with_run(run))  # returns immediately


def test_wait_returns_when_review_finishes(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    run = SimpleNamespace(request_done=threading.Event())
    threading.Timer(0.05, run.request_done.set).start()
    monkeypatch.setattr(cli_shutdown, "_KANBAN_REVIEW_WAIT_SECONDS", 5.0)
    cli_shutdown._wait_for_background_review(_cli_with_run(run))
    assert run.request_done.is_set()


def test_wait_is_bounded_when_review_hangs(monkeypatch, caplog):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    run = SimpleNamespace(request_done=threading.Event())
    monkeypatch.setattr(cli_shutdown, "_KANBAN_REVIEW_WAIT_SECONDS", 0.1)
    with caplog.at_level("WARNING"):
        cli_shutdown._wait_for_background_review(_cli_with_run(run))
    assert not run.request_done.is_set()
    assert "still running" in caplog.text


def test_wait_without_a_review_run_is_noop(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.setattr(cli_shutdown, "_KANBAN_REVIEW_WAIT_SECONDS", 5.0)
    cli_shutdown._wait_for_background_review(_cli_with_run(None))


# --- kanban.background_review: per-profile, default off ---------------------------------


def test_the_shipped_default_is_off():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["kanban"]["background_review"] is False


@pytest.mark.parametrize("value,expected", [(True, True), ("true", True), (False, False), (None, False), ("no", False)])
def test_opt_in_reads_the_profile_config(monkeypatch, value, expected):
    import importlib

    import agent.background_review as br

    importlib.reload(br)  # undo the autouse stub on the module under test
    cfg = {"kanban": {"background_review": value}} if value is not None else {"kanban": {}}
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: cfg)
    assert br.kanban_background_review_enabled() is expected


def test_unreadable_config_leaves_the_review_off(monkeypatch):
    import importlib

    import agent.background_review as br

    importlib.reload(br)

    def boom():
        raise RuntimeError("config backend down")

    monkeypatch.setattr("hermes_cli.config.load_config_readonly", boom)
    assert br.kanban_background_review_enabled() is False


def test_worker_turn_requires_both_the_dispatcher_context_and_the_opt_in(monkeypatch):
    import importlib

    import agent.background_review as br

    importlib.reload(br)
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.setattr("agent.delegation_context.is_dispatcher_owned_worker_context", lambda: True)
    monkeypatch.setattr(br, "kanban_background_review_enabled", lambda: False)
    assert br.kanban_worker_turn() is False
    monkeypatch.setattr(br, "kanban_background_review_enabled", lambda: True)
    assert br.kanban_worker_turn() is True
    monkeypatch.delenv("HERMES_KANBAN_TASK")
    assert br.kanban_worker_turn() is False
