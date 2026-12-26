"""``gateway.client_env_passthrough``: a finite (``chat -q``) turn gets its client's allowlisted environment.

These tests pin the filter, the in-memory handoff (never the durable payload), the per-admission binding,
the child-env bridge and the snapshot exclusion that keeps one run's value from reaching a later run."""
from __future__ import annotations

import asyncio
import os
import time
import types

import pytest

import gateway.run  # module-level: its first import probes the checkout (home_io_guard)
import gateway.session_controls
from gateway import session_client_env as sce
from gateway.session_context import client_env, get_session_env
from persistence.core.errors import AuthorityRefusal as RuntimeStoreError

ALLOW = ("MY_JOB_*", "EXACT_NAME")


@pytest.fixture(autouse=True)
def _no_inbox_continue(monkeypatch):
    async def _none(connection, ref):
        return None
    import gateway.session_inbox
    monkeypatch.setattr(gateway.session_inbox, "continue_if_inbox", _none)


@pytest.fixture(autouse=True)
def _clean_registry():
    with sce._lock:
        sce._pending.clear()
    yield
    with sce._lock:
        sce._pending.clear()


def test_patterns_read_the_gateway_list_and_ignore_bare_star():
    assert sce.patterns({"gateway": {"client_env_passthrough": ["MY_JOB_*", " X ", "*", ""]}}) == ("MY_JOB_*", "X")
    assert sce.patterns({"gateway": {"client_env_passthrough": "A_*, B"}}) == ("A_*", "B")
    assert sce.patterns({"gateway": {}}) == ()
    assert sce.patterns({}) == ()
    assert sce.patterns(None) == ()


@pytest.mark.parametrize("name,ok", [
    ("MY_JOB_API_KEY", True), ("MY_JOB_", True), ("EXACT_NAME", True), ("EXACT_NAME_2", False),
    ("OTHER", False),
    # Always refused, whatever the allowlist says.
    ("PATH", False), ("HOME", False), ("HERMES_HOME", False), ("PYTHONPATH", False), ("LD_PRELOAD", False),
    ("DYLD_INSERT_LIBRARIES", False), ("_HERMES_FORCE_OPENAI_API_KEY", False), ("HERMES_SESSION_ID", False),
    ("BAD=NAME", False), ("", False),
])
def test_allowed(name, ok):
    assert sce.allowed(name, ALLOW + ("PATH", "LD_*", "HERMES_SESSION_*", "_HERMES_FORCE_*", "HOME")) is ok


def test_select_takes_only_allowed_names_and_nothing_when_list_is_empty():
    environ = {"MY_JOB_RUN_ID": "r1", "MY_JOB_API_KEY": "k", "OPENAI_API_KEY": "secret", "PATH": "/bin"}
    assert sce.select(environ, ALLOW) == {"MY_JOB_API_KEY": "k", "MY_JOB_RUN_ID": "r1"}
    assert sce.select(environ, ()) == {}
    assert sce.select({"MY_JOB_BIG": "x" * (sce.MAX_VALUE + 1)}, ALLOW) == {}


def test_admit_filters_by_the_owner_list_and_needs_a_finite_native_turn():
    params = {"finite": True, "client_env": {"MY_JOB_RUN_ID": "r1", "OPENAI_API_KEY": "sneaky"}}
    assert sce.admit(params, native_owner=True, allow=ALLOW) == {"MY_JOB_RUN_ID": "r1"}
    assert sce.admit(params, native_owner=False, allow=ALLOW) == {}
    assert sce.admit({**params, "finite": False}, native_owner=True, allow=ALLOW) == {}
    assert sce.admit(params, native_owner=True, allow=()) == {}
    assert sce.admit({"finite": True}, native_owner=True, allow=ALLOW) == {}


@pytest.mark.parametrize("bad", [["MY_JOB_RUN_ID"], {"MY_JOB_RUN_ID": 1}, {1: "x"},
                                 {"MY_JOB_RUN_ID": "a\0b"}, {f"MY_JOB_{i}": "v" for i in range(sce.MAX_VARS + 1)}])
def test_admit_refuses_a_malformed_value(bad):
    with pytest.raises(RuntimeStoreError):
        sce.admit({"finite": True, "client_env": bad}, native_owner=True, allow=ALLOW)


def test_stash_is_taken_once_and_expires(monkeypatch):
    sce.stash("s1", "req1", {"MY_JOB_RUN_ID": "r1"})
    assert sce.take("s1", "req1") == {"MY_JOB_RUN_ID": "r1"}
    assert sce.take("s1", "req1") == {}
    sce.stash("s1", "req2", {"MY_JOB_RUN_ID": "r2"})
    now = time.monotonic()
    monkeypatch.setattr(sce.time, "monotonic", lambda: now + sce.TTL_S + 1)
    assert sce.take("s1", "req2") == {}
    assert sce.pending_count() == 0


def test_stash_is_bounded():
    for i in range(sce.MAX_PENDING + 5):
        sce.stash("s", f"r{i}", {"MY_JOB_X": str(i)})
    assert sce.pending_count() == sce.MAX_PENDING
    assert sce.take("s", "r0") == {}  # the oldest went first
    assert sce.take("s", f"r{sce.MAX_PENDING + 4}") == {"MY_JOB_X": str(sce.MAX_PENDING + 4)}


def test_scope_binds_for_the_admission_and_resets(monkeypatch):
    monkeypatch.setenv("MY_JOB_RUN_ID", "gateway-process-value")
    sce.stash("s1", "req1", {"MY_JOB_RUN_ID": "run-1"})
    row = {"target_session_id": "s1", "request_id": "req1", "admission_id": "a1"}
    with sce.client_env_scope(row) as env:
        assert env["MY_JOB_RUN_ID"] == "run-1"
        assert client_env()["MY_JOB_RUN_ID"] == "run-1"
        assert get_session_env("MY_JOB_RUN_ID") == "run-1"
    assert client_env() == {}
    assert get_session_env("MY_JOB_RUN_ID") == "gateway-process-value"
    # A second execution of the same admission (an owner replay) gets nothing.
    with sce.client_env_scope(row) as env:
        assert env == {} and client_env() == {}


def test_scope_binding_reaches_a_thread_that_copies_the_context():
    import contextvars
    import threading
    sce.stash("s1", "req1", {"MY_JOB_TASK_ID": "t1"})
    seen = {}
    with sce.client_env_scope({"target_session_id": "s1", "request_id": "req1"}):
        ctx = contextvars.copy_context()
        t = threading.Thread(target=lambda: seen.update(ctx.run(client_env)))
        t.start()
        t.join()
    assert seen == {"MY_JOB_TASK_ID": "t1"}


def test_child_env_bridge_carries_the_forwarded_values(monkeypatch):
    from terminal_backends.local import _inject_session_context_env
    sce.stash("s1", "req1", {"MY_JOB_API_URL": "http://run", "MY_JOB_RUN_ID": "run-1"})
    env = {"MY_JOB_RUN_ID": "stale-owner-value", "KEEP": "1"}
    with sce.client_env_scope({"target_session_id": "s1", "request_id": "req1"}):
        _inject_session_context_env(env)
    assert env["MY_JOB_RUN_ID"] == "run-1" and env["MY_JOB_API_URL"] == "http://run" and env["KEEP"] == "1"
    env2 = {"KEEP": "1"}
    _inject_session_context_env(env2)  # no turn bound: nothing added
    assert "MY_JOB_RUN_ID" not in env2


def test_forwarded_names_never_persist_in_the_shared_snapshot():
    from terminal_backends.environment import BaseEnvironment
    from terminal_backends.environment_session_env import _wrap_command_script

    class _Env(BaseEnvironment):
        def cleanup(self):
            pass

        def _run_bash(self, *a, **k):
            raise AssertionError("not used")
    env = object.__new__(_Env)
    env._profile_scoped_passthrough = False
    env._snapshot_passthrough_names = set()
    assert env._snapshot_excluded_passthrough_names() == ()
    sce.stash("s1", "req1", {"MY_JOB_API_KEY": "k1", "MY_JOB_RUN_ID": "r1"})
    with sce.client_env_scope({"target_session_id": "s1", "request_id": "req1"}):
        names = env._snapshot_excluded_passthrough_names()
    assert names == ("MY_JOB_API_KEY", "MY_JOB_RUN_ID")
    # Monotonic: a later turn without them still excludes (and unsets) them, so an earlier run's value
    # sourced from an old snapshot can never reach it.
    assert env._snapshot_excluded_passthrough_names() == names
    script = _wrap_command_script("true", quoted_cwd="/tmp", quoted_snap="/tmp/s.sh", snap_tmp_template="/tmp/s.XXX",
                                  passthrough_names=names, snapshot_ready=True, cwd_marker="M")
    assert "MY_JOB_API_KEY" in script and "k1" not in script


class _Authority:
    def __init__(self, db_path, status="queued"):
        # The owner finds the profile home through its storage handle's scope.
        self.persistence = types.SimpleNamespace(scope=types.SimpleNamespace(profile_dir=str(db_path.parent)))
        self.submitted, self.sessions = [], {}
        self.runner = None

    def authorize(self, actor, ref, permission):
        return None

    async def submit(self, actor, submission, **kwargs):
        self.submitted.append(submission)
        return types.SimpleNamespace(status="queued", admission_id="adm-1", execution_generation=None)


@pytest.fixture(autouse=True)
def _plain_config_reader(monkeypatch):
    # The owner reads the profile's config.yaml beside its state.db; read it plainly here (the suite's
    # home isolation keeps the effective-config loader away from temp homes).
    from ruamel.yaml import YAML

    def read(path=None):
        return YAML(typ="safe").load(open(path)) if path and os.path.exists(path) else {}
    monkeypatch.setattr("gateway.run._load_gateway_config", read)


def _controls(tmp_path, native=True, config="gateway:\n  client_env_passthrough: ['MY_JOB_*']\n"):
    from gateway.session_controls import AuthorityConnection
    (tmp_path / "config.yaml").write_text(config)
    conn = object.__new__(AuthorityConnection)
    conn.authority = _Authority(tmp_path / "state.db")
    conn.actor = types.SimpleNamespace(subject="owner")
    conn._operator = None
    conn._typed_voice_stop = _no_typed_voice_stop
    conn.native_owner = native
    conn.transport = None
    conn.subscriptions = {"s1": object()}
    conn._finite_owned = {}
    conn._admitted_staged, conn.staged_images = {}, {}
    return conn


def _submit(conn, params):
    from gateway.session_contract import SessionRef
    from dataclasses import asdict

    async def run():
        import gateway.session_controls as sc
        orig = sc.asdict
        sc.asdict = lambda r: vars(r)
        try:
            return await conn.submit(SessionRef("default", "s1"), params)
        finally:
            sc.asdict = orig
    return asyncio.run(run())


def test_submit_keeps_client_env_out_of_the_durable_payload(tmp_path):
    conn = _controls(tmp_path)
    _submit(conn, {"session_id": "s1", "submission_id": "req1", "text": "hi", "finite": True,
                   "client_env": {"MY_JOB_API_KEY": "k1", "OPENAI_API_KEY": "nope"}})
    (submission,) = conn.authority.submitted
    assert "client_env" not in submission.payload
    assert "k1" not in repr(submission.payload)
    assert sce.take("s1", "req1") == {"MY_JOB_API_KEY": "k1"}


def test_submit_forwards_nothing_without_an_owner_allowlist_or_for_a_remote_viewer(tmp_path):
    conn = _controls(tmp_path, config="gateway: {}\n")
    _submit(conn, {"session_id": "s1", "submission_id": "req1", "text": "hi", "finite": True,
                   "client_env": {"MY_JOB_API_KEY": "k1"}})
    assert sce.take("s1", "req1") == {}
    remote_home = tmp_path / "remote"
    remote_home.mkdir()
    conn = _controls(remote_home, native=False)
    _submit(conn, {"session_id": "s1", "submission_id": "req2", "text": "hi", "finite": True,
                   "client_env": {"MY_JOB_API_KEY": "k1"}})
    assert sce.take("s1", "req2") == {}


def test_submit_discards_the_stash_when_admission_fails(tmp_path):
    conn = _controls(tmp_path)

    async def boom(actor, submission, **kwargs):
        raise RuntimeStoreError("session_busy")
    conn.authority.submit = boom
    with pytest.raises(RuntimeStoreError):
        _submit(conn, {"session_id": "s1", "submission_id": "req1", "text": "hi", "finite": True,
                       "client_env": {"MY_JOB_API_KEY": "k1"}})
    assert sce.pending_count() == 0


def test_client_sends_only_its_allowlisted_names(monkeypatch):
    from hermes_cli import gateway_agent
    monkeypatch.setattr("hermes_cli.config.load_config_readonly",
                        lambda *a, **k: {"gateway": {"client_env_passthrough": ["FORWARD_TEST_*"]}})
    monkeypatch.setenv("FORWARD_TEST_RUN_ID", "r1")
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    assert gateway_agent._client_env_for_turn() == {"FORWARD_TEST_RUN_ID": "r1"}
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda *a, **k: {})
    assert gateway_agent._client_env_for_turn() == {}


def test_submit_params_carry_client_env_only_on_a_finite_turn(monkeypatch):
    from hermes_cli import gateway_agent
    monkeypatch.setattr(gateway_agent, "_client_env_for_turn", lambda: {"MY_JOB_RUN_ID": "r1"})
    agent = object.__new__(gateway_agent.GatewayAgent)
    agent.__dict__.update(_voice_turn_pending=False, _pending_cli_user_message=None, clarify_callback=None,
                          _moa_preset=None, _client_surface_pending=None)
    agent.__dict__["_finite"] = True
    monkeypatch.setattr(gateway_agent.GatewayAgent, "session_id", property(lambda self: "s1"))
  
    monkeypatch.setattr(gateway_agent.GatewayAgent, "_state", lambda self: types.SimpleNamespace(info={}))
    monkeypatch.setattr(gateway_agent.GatewayAgent, "_take_turn_route", lambda self: None)
    params = agent._submit_params("hello", None, None)
    assert params["client_env"] == {"MY_JOB_RUN_ID": "r1"} and params["finite"] is True
    agent.__dict__["_finite"] = False
    assert "client_env" not in agent._submit_params("hello", None, None)


def test_wire_contract_accepts_client_env():
    from tui_gateway.contracts.canonical_sessions import CanonicalSubmitParams
    parsed = CanonicalSubmitParams.model_validate({"session_id": "s1", "text": "hi", "finite": True,
                                                   "client_env": {"MY_JOB_RUN_ID": "r1"}})
    assert parsed.client_env == {"MY_JOB_RUN_ID": "r1"}


async def _no_typed_voice_stop(ref, params):
    return False
