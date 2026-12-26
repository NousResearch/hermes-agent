"""Lease broker: process-local tokens, host and profile binding, caller kind."""

from __future__ import annotations

import contextvars
import gc
import hashlib
import hmac
import logging
import threading
import weakref
from types import SimpleNamespace

import pytest

import agent.delegated_mcp_scope as scope
from agent.delegated_mcp_scope import (
    CALLER_KINDS,
    DelegatedMcpLease,
    DelegatedMcpLeaseError,
    derive_caller_kind,
    issue_lease,
    purge_agent_leases,
    revoke_lease,
    validate_lease,
)
from hermes_constants import (
    reset_hermes_home_key_cache,
    reset_hermes_home_override,
    set_hermes_home_override,
)
from persistence.conversation.sessions import SessionLineageKind

_PROBE = contextvars.ContextVar("delegated_mcp_scope_probe", default="driver")


class _Agent:
    def __init__(self, session_id="sess-1"):
        self.session_id = session_id
        self._current_turn_id = None
        self._delegate_depth = 0
        self._persist_disabled = False
        self.platform = None
        self._oneshot_session = None


@pytest.fixture(autouse=True)
def _isolated_broker(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    token = set_hermes_home_override(tmp_path)
    reset_hermes_home_key_cache()
    monkeypatch.setattr(scope, "_lookup_session", lambda session_id: None)
    with scope._LOCK:
        scope._ROWS.clear()
    yield tmp_path
    with scope._LOCK:
        scope._ROWS.clear()
    reset_hermes_home_override(token)
    reset_hermes_home_key_cache()


def _issue(agent=None, *, turn_id="turn-1", host_id="stdio", project=None, cwd=None, session_id="sess-1"):
    agent = _Agent(session_id) if agent is None else agent
    agent._current_turn_id = turn_id
    lease = issue_lease(agent, turn_id=turn_id, host_id=host_id, project=project, cwd=cwd)
    return agent, lease


def _set_source(name: str) -> None:
    from gateway.session_policy import _ACTIVE_POLICY

    _ACTIVE_POLICY.set(SimpleNamespace(source=name, platform="cli"))


def _record(**kwargs):
    base = {"source": "cli", "chat_type": "dm", "lineage_kind": None, "model_config": {}}
    base.update(kwargs)
    return SimpleNamespace(**base)


def test_docstring_names_fail_closed_rules():
    text = scope.__doc__ or ""
    assert "operator" in text and "oneshot" in text
    assert "caller_kind" in text
    assert "prompt" in text
    assert "session_id" in text or "identity" in text.lower()


def test_run_turn_field_keeps_turn_id():
    from agent.delegated_runtime import DelegatedRuntimeSpec

    assert "run_turn" in DelegatedRuntimeSpec.__dataclass_fields__
    assert "turn_id=None" in (DelegatedRuntimeSpec.__doc__ or "")


def test_lease_shape_and_token_entropy(monkeypatch):
    import secrets as secrets_mod

    seen = {}
    original = secrets_mod.token_urlsafe

    def _token(nbytes):
        seen["nbytes"] = nbytes
        return original(nbytes)

    monkeypatch.setattr(scope.secrets, "token_urlsafe", _token)
    _agent, lease = _issue(project="proj", cwd="/work")
    assert seen["nbytes"] == 32
    assert len(lease.token) == 43
    assert isinstance(lease, DelegatedMcpLease)
    assert set(DelegatedMcpLease.__dataclass_fields__) == {
        "token",
        "agent_ref",
        "context",
        "home_key",
        "session_id",
        "turn_id",
        "project",
        "cwd",
        "caller_kind",
        "host_id",
        "issued_at",
    }
    assert lease.session_id == "sess-1"
    assert lease.turn_id == "turn-1"
    assert lease.project == "proj"
    assert lease.cwd == "/work"
    assert lease.host_id == "stdio"
    assert lease.caller_kind in CALLER_KINDS
    assert isinstance(lease.agent_ref, weakref.ref)
    assert lease.token not in repr(lease)
    assert not hasattr(scope, "LEASE_TTL_SECONDS")
    assert type(scope._LOCK) is type(threading.Lock())
    assert type(scope._LOCK) is not type(threading.RLock())


def test_token_is_absent_from_hermes_home_files(tmp_path, monkeypatch):
    monkeypatch.setattr(scope, "_lookup_session", lambda session_id: None)
    _agent, lease = _issue()
    blob = b""
    for path in tmp_path.rglob("*"):
        if path.is_file():
            blob += path.read_bytes()
    assert lease.token.encode() not in blob


def test_validate_matching_host_and_profile_is_multi_use():
    _agent, lease = _issue()
    first = validate_lease(lease.token, expected_host_id="stdio", expected_home_key=lease.home_key)
    second = validate_lease(lease.token, expected_host_id="stdio")
    assert first.token == lease.token
    assert second.token == lease.token
    assert len(scope._ROWS) == 1


def test_other_profile_rejects_without_spending_the_row():
    _agent, lease = _issue()
    with pytest.raises(DelegatedMcpLeaseError) as raised:
        validate_lease(lease.token, expected_host_id="stdio", expected_home_key="other-profile")
    assert raised.value.code == "lease_rejected"
    assert str(raised.value) == "lease rejected"
    assert lease.token not in str(raised.value)
    assert "other_profile" not in str(raised.value)
    again = validate_lease(lease.token, expected_host_id="stdio", expected_home_key=lease.home_key)
    assert again.token == lease.token


def test_stdio_and_t3_hosts_do_not_satisfy_each_other():
    stdio_agent, stdio_lease = _issue(host_id="stdio")
    local_agent, local_lease = _issue(host_id="local", session_id="sess-2")
    named_agent, named_lease = _issue(host_id="t3-host-a", session_id="sess-3")
    assert stdio_agent is not local_agent and named_agent is not stdio_agent
    with pytest.raises(DelegatedMcpLeaseError) as raised:
        validate_lease(stdio_lease.token, expected_host_id="local", expected_home_key=stdio_lease.home_key)
    assert raised.value.code == "lease_rejected"
    assert stdio_lease.token not in str(raised.value)
    validate_lease(stdio_lease.token, expected_host_id="stdio", expected_home_key=stdio_lease.home_key)
    with pytest.raises(DelegatedMcpLeaseError):
        validate_lease(local_lease.token, expected_host_id="stdio")
    validate_lease(local_lease.token, expected_host_id="local")
    with pytest.raises(DelegatedMcpLeaseError):
        validate_lease(named_lease.token, expected_host_id="stdio")
    with pytest.raises(DelegatedMcpLeaseError):
        validate_lease(stdio_lease.token, expected_host_id="t3-host-a")
    validate_lease(named_lease.token, expected_host_id="t3-host-a")


def test_revoke_is_idempotent_and_unknown_tokens_are_noop():
    _agent, lease = _issue()
    revoke_lease(lease.token)
    revoke_lease(lease.token)
    revoke_lease("not-a-lease")
    revoke_lease(None)
    with pytest.raises(DelegatedMcpLeaseError) as raised:
        validate_lease(lease.token, expected_host_id="stdio")
    assert raised.value.code == "lease_rejected"
    assert lease.token not in str(raised.value)


def test_second_issue_purges_only_that_agent():
    agent, first = _issue(turn_id="turn-1")
    other, kept = _issue(turn_id="turn-1", session_id="sess-2")
    agent._current_turn_id = "turn-2"
    _agent, second = _issue(agent, turn_id="turn-2", session_id=agent.session_id)
    with pytest.raises(DelegatedMcpLeaseError):
        validate_lease(first.token, expected_host_id="stdio")
    assert validate_lease(second.token, expected_host_id="stdio").turn_id == "turn-2"
    assert validate_lease(kept.token, expected_host_id="stdio").session_id == "sess-2"
    purge_agent_leases(other)
    with pytest.raises(DelegatedMcpLeaseError):
        validate_lease(kept.token, expected_host_id="stdio")
    assert validate_lease(second.token, expected_host_id="stdio").token == second.token


def test_dead_weakref_fails_closed_and_drops_the_row(caplog):
    def _ephemeral():
        agent = _Agent()
        agent._current_turn_id = "turn-1"
        return issue_lease(agent, turn_id="turn-1", host_id="stdio").token

    token = _ephemeral()
    gc.collect()
    caplog.set_level(logging.INFO, logger="agent.delegated_mcp_scope")
    with pytest.raises(DelegatedMcpLeaseError) as raised:
        validate_lease(token, expected_host_id="stdio", tool_name="todo_list")
    assert raised.value.code == "lease_rejected"
    assert token not in str(raised.value)
    assert "parent_gone" not in str(raised.value)
    assert "parent_gone" in caplog.text
    assert token not in caplog.text
    caplog.clear()
    with pytest.raises(DelegatedMcpLeaseError):
        validate_lease(token, expected_host_id="stdio")
    assert "unknown_token" in caplog.text
    assert "parent_gone" not in caplog.text


def test_turn_move_fails_closed_without_revoke(caplog):
    agent, lease = _issue()
    agent._current_turn_id = "turn-2"
    caplog.set_level(logging.INFO, logger="agent.delegated_mcp_scope")
    with pytest.raises(DelegatedMcpLeaseError) as raised:
        validate_lease(lease.token, expected_host_id="stdio", tool_name="memory")
    assert str(raised.value) == "lease rejected"
    assert "turn_moved_on" not in str(raised.value)
    assert lease.token not in str(raised.value)
    assert "turn_moved_on" in caplog.text
    correlation = hashlib.sha256(lease.token.encode()).hexdigest()[:8]
    assert correlation in caplog.text
    assert "memory" in caplog.text
    assert lease.session_id in caplog.text
    assert lease.token not in caplog.text
    assert len(scope._ROWS) == 1
    agent._current_turn_id = "turn-1"
    assert validate_lease(lease.token, expected_host_id="stdio").token == lease.token


def test_rejection_log_uses_correlation_not_the_token(caplog):
    _agent, _lease = _issue()
    caplog.set_level(logging.INFO, logger="agent.delegated_mcp_scope")
    with pytest.raises(DelegatedMcpLeaseError):
        validate_lease("missing-token", expected_host_id="stdio", tool_name="cronjob_manage")
    assert "unknown_token" in caplog.text
    assert "cronjob_manage" in caplog.text
    assert "stdio" in caplog.text
    correlation = hashlib.sha256(b"missing-token").hexdigest()[:8]
    assert correlation in caplog.text
    assert "missing-token" not in caplog.text


def test_unknown_token_compares_every_row_then_the_dummy(monkeypatch):
    _agent_a, first = _issue(session_id="sess-a")
    _agent_b, second = _issue(session_id="sess-b")
    calls = []
    real = hmac.compare_digest

    def _spy(left, right):
        calls.append((left, right))
        return real(left, right)

    monkeypatch.setattr(hmac, "compare_digest", _spy)
    with pytest.raises(DelegatedMcpLeaseError) as raised:
        validate_lease("not-issued", expected_host_id="stdio")
    assert raised.value.code == "lease_rejected"
    assert len(calls) == 3
    assert {calls[0][1], calls[1][1]} == {first.token, second.token}
    assert calls[2][1] == scope._DUMMY_LEASE
    assert len(scope._DUMMY_LEASE) == 43
    assert calls[2][0] == "not-issued"


def test_hit_and_empty_table_also_compare_the_dummy(monkeypatch):
    calls = []
    real = hmac.compare_digest

    def _spy(left, right):
        calls.append((left, right))
        return real(left, right)

    monkeypatch.setattr(hmac, "compare_digest", _spy)
    with pytest.raises(DelegatedMcpLeaseError):
        validate_lease("nobody", expected_host_id="stdio")
    assert len(calls) == 1
    assert calls[0][1] == scope._DUMMY_LEASE
    calls.clear()
    _agent, lease = _issue()
    calls.clear()
    validate_lease(lease.token, expected_host_id="stdio", expected_home_key=lease.home_key)
    assert len(calls) == 2
    assert calls[0][1] == lease.token
    assert calls[1][1] == scope._DUMMY_LEASE


def test_non_string_and_overlong_tokens_are_unknown(monkeypatch):
    _agent, lease = _issue()
    calls = []
    real = hmac.compare_digest

    def _spy(left, right):
        calls.append((type(left), type(right), right))
        return real(left, right)

    monkeypatch.setattr(hmac, "compare_digest", _spy)
    for bad in (None, 12, "x" * 129):
        calls.clear()
        with pytest.raises(DelegatedMcpLeaseError) as raised:
            validate_lease(bad, expected_host_id="stdio")
        assert raised.value.code == "lease_rejected"
        assert len(calls) == 2
        assert all(left is str and right is str for left, right, _token in calls)
        assert calls[-1][2] == scope._DUMMY_LEASE
    assert validate_lease(lease.token, expected_host_id="stdio").token == lease.token


def test_host_id_is_required():
    agent = _Agent()
    with pytest.raises(ValueError):
        issue_lease(agent, turn_id="turn-1", host_id="")
    with pytest.raises(ValueError):
        issue_lease(agent, turn_id="turn-1", host_id=None)


def test_tool_body_sees_turn_context_and_driver_does_not():
    def _turn():
        _PROBE.set("turn-value")
        agent = _Agent()
        agent._current_turn_id = "turn-1"
        return issue_lease(agent, turn_id="turn-1", host_id="stdio")

    lease = contextvars.copy_context().run(_turn)
    assert _PROBE.get() == "driver"
    assert lease.context.copy().run(_PROBE.get) == "turn-value"
    assert _PROBE.get() == "driver"


@pytest.mark.parametrize(
    ("source",),
    [("kanban",), ("tool",), ("oneshot",), ("a2a",)],
)
def test_context_source_without_a_row_is_oneshot(monkeypatch, source):
    calls = []

    def _lookup(session_id):
        calls.append(session_id)

    monkeypatch.setattr(scope, "_lookup_session", _lookup)
    agent = _Agent("sess-ctx")

    def _turn():
        _set_source(source)
        return derive_caller_kind(agent)

    kind = contextvars.copy_context().run(_turn)
    assert kind == "oneshot"
    assert kind in CALLER_KINDS
    assert calls == []


def test_derive_caller_kind_matrix(monkeypatch):
    cases = []

    def _run(agent, setup=None, lookup=None):
        if lookup is not None:
            monkeypatch.setattr(scope, "_lookup_session", lookup)

        def _turn():
            if setup is not None:
                setup()
            return derive_caller_kind(agent)

        kind = contextvars.copy_context().run(_turn)
        assert kind in CALLER_KINDS
        return kind

    agent = _Agent("sess-1")
    agent._delegate_depth = 2
    agent.platform = "cron"
    assert _run(agent) == "subagent"

    agent = _Agent("sess-1")
    agent._persist_disabled = True
    agent.platform = "cron"
    assert _run(agent) == "fork"

    agent = _Agent("sess-1")
    agent.platform = "cron"
    assert _run(agent) == "cron"

    agent = _Agent("sess-1")

    def _child():
        from agent.delegation_context import _DELEGATED_CHILD_CONTEXT

        _DELEGATED_CHILD_CONTEXT.set(True)

    assert _run(agent, _child) == "subagent"

    def _fork():
        from agent.turn_facade import _FORK_ORIGIN

        _FORK_ORIGIN.set("plugin_fork:demo")

    assert _run(_Agent("sess-1"), _fork) == "fork"

    def _cron():
        from cron.execution_identity import CronExecution, _BoundCronExecution, _CURRENT
        from hermes_constants import hermes_home_key

        execution = CronExecution("job", "name", "exec", "builtin", None, None, "default")
        _CURRENT.set(_BoundCronExecution(execution, {}, hermes_home_key()))

    assert _run(_Agent("sess-1"), _cron) == "cron"

    def _origin():
        from gateway.session_context import _SESSION_TURN_EVENT

        _SESSION_TURN_EVENT.set(SimpleNamespace(turn_origin=lambda: "process_notification"))

    assert _run(_Agent("sess-1"), _origin) == "oneshot"

    flagged = _Agent("sess-1")
    flagged._oneshot_session = True
    assert _run(flagged) == "oneshot"

    blank = _Agent("   ")
    assert _run(blank) == "oneshot"
    missing = _Agent(None)
    assert _run(missing) == "oneshot"

    def _subagent_row(session_id):
        return _record(source="subagent")

    assert _run(_Agent("sess-1"), lookup=_subagent_row) == "subagent"

    def _lineage(session_id):
        return _record(lineage_kind=SessionLineageKind.DELEGATE)

    assert _run(_Agent("sess-1"), lookup=_lineage) == "subagent"

    def _delegated_from(session_id):
        return _record(model_config={"_delegate_from": "parent"})

    assert _run(_Agent("sess-1"), lookup=_delegated_from) == "subagent"

    def _cron_row(session_id):
        return _record(source="cron")

    assert _run(_Agent("sess-1"), lookup=_cron_row) == "cron"

    def _webhook(session_id):
        return _record(source="webhook")

    assert _run(_Agent("sess-1"), lookup=_webhook) == "oneshot"

    def _group(session_id):
        return _record(chat_type="group")

    assert _run(_Agent("sess-1"), lookup=_group) == "oneshot"

    def _clean(session_id):
        return _record(source="cli", chat_type=None)

    assert _run(_Agent("sess-1"), lookup=_clean) == "operator"
    # A row we cannot read fails closed: no record is not proof of an operator,
    # and "operator" is the only kind allowed to reach cronjob_manage.
    assert _run(_Agent("sess-1"), lookup=lambda session_id: None) == "oneshot"

    def _explode(session_id):
        raise RuntimeError("db down")

    assert _run(_Agent("sess-1"), lookup=_explode) == "oneshot"
    assert cases == []


def test_raising_context_probe_is_oneshot_and_skips_the_record(monkeypatch, caplog):
    calls = []

    def _lookup(session_id):
        calls.append(session_id)

    def _boom():
        raise RuntimeError("probe secret value")

    monkeypatch.setattr(scope, "_lookup_session", _lookup)
    monkeypatch.setattr("hermes_cli.plugin_session.session_source", _boom)
    caplog.set_level(logging.DEBUG, logger="agent.delegated_mcp_scope")
    assert derive_caller_kind(_Agent("sess-1")) == "oneshot"
    assert calls == []
    assert "probe secret value" not in caplog.text


def test_non_ascii_token_compares_the_dummy_and_rejects(monkeypatch):
    """A non-ASCII token must not reach hmac.compare_digest as a mixed-type pair."""
    _agent, lease = _issue()
    calls = []
    real = hmac.compare_digest

    def _spy(left, right):
        calls.append((left, right))
        return real(left, right)

    monkeypatch.setattr(hmac, "compare_digest", _spy)
    presented = "lease-" + "é"
    assert len(presented) <= 128
    with pytest.raises(DelegatedMcpLeaseError) as raised:
        validate_lease(presented, expected_host_id="stdio")
    assert raised.value.code == "lease_rejected"
    assert str(raised.value) == "lease rejected"
    assert calls
    assert all(left == scope._DUMMY_LEASE and isinstance(right, str) for left, right in calls)
    assert calls[-1] == (scope._DUMMY_LEASE, scope._DUMMY_LEASE)
    assert presented not in {side for pair in calls for side in pair}
    assert validate_lease(lease.token, expected_host_id="stdio").token == lease.token


def test_empty_host_mismatch_keeps_a_dead_row_until_parent_check(caplog):
    def _ephemeral():
        agent = _Agent()
        agent._current_turn_id = "turn-1"
        return issue_lease(agent, turn_id="turn-1", host_id="stdio")

    lease = _ephemeral()
    gc.collect()
    caplog.set_level(logging.INFO, logger="agent.delegated_mcp_scope")
    with pytest.raises(DelegatedMcpLeaseError):
        validate_lease(lease.token, expected_host_id="local")
    assert "other_host" in caplog.text
    assert len(scope._ROWS) == 1
