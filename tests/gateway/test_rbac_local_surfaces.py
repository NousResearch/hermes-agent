"""RBAC stage D part 7: local surfaces (CLI, batch, Kanban, ``hermes serve`` without login).

Design §2/§11/§13 (Req 4, 5, 11, 13): local surfaces run as the OS process user.  The
``local:<os-subject>`` identity is a verified subject (provenance ``os-process``) but takes a
role ONLY through an explicit ``subjects.local`` entry — ``default_role`` never applies to
``local`` (design §1).

- ``hermes serve`` / TUI without a transport login has no verified identity -> deny (``[]`` +
  one WARN), no fallback to ``local:owner``.
- Active ``toolset_rbac`` without an entry for this OS user: a batch aborts before any agent,
  the Kanban dispatcher spawns no worker (card stays ``ready``, no claim, no failure count),
  the CLI starts with no toolsets (``[]`` + one WARN).
- With an entry the role filters toolsets on CLI, batch and Kanban; the dispatcher worker's
  ``kanban`` lifecycle toolset is granted only when the role permits it (appended when missing,
  removed from the selection when the worker's launch policy already carries it; no bypass, I3).
- Without a ``toolset_rbac`` block every surface behaves exactly as today (I4).

Invariants (Nachtrag 31.12.2026): I1 fail-closed, I2 central core in gateway.toolset_access,
I3 no bypass, I4 no block = unchanged, I5 claimed principal/host-owner values never count.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import pytest

from gateway.toolset_access import AccessSubject, current_os_subject_id

OS_SUBJECT = current_os_subject_id()
FOREIGN_SUBJECT = "other-account-9f3"


def _os_process_subject() -> AccessSubject:
    return AccessSubject("local", current_os_subject_id(), True, "os-process")


def _config_text(*, local_role: str | None = None, foreign_local: str | None = None,
                 default_role: str | None = None) -> str:
    """Profile config.yaml text: ``platform_toolsets.cli`` plus an optional ``toolset_rbac`` block."""
    lines = [
        "platform_toolsets:",
        "  cli: [web, terminal, todo]",
        "toolset_rbac:",
        "  toolset_roles:",
        '    owner: ["*"]',
        '    member: ["web", "todo"]',
        '    guest: ["todo"]',
        "  subjects:",
        '    telegram: {"123": "guest"}',
    ]
    if local_role or foreign_local:
        lines.append("    local:")
        if local_role:
            lines.append(f"      {json.dumps(OS_SUBJECT)}: {local_role}")
        if foreign_local:
            lines.append(f'      {json.dumps(f"local:{foreign_local}")}: owner')
    if default_role:
        lines.append(f"  default_role: {default_role}")
    return "\n".join(lines) + "\n"


def _no_gating_text() -> str:
    return "platform_toolsets:\n  cli: [web, terminal, todo]\nagent:\n  max_turns: 10\n"


DENY_VARIANTS = {
    "no_local_entry": {},
    "default_role_only": {"default_role": "guest"},
    "foreign_local_entry": {"foreign_local": FOREIGN_SUBJECT, "default_role": "guest"},
}


def _write_config(home: Path, text: str) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(text, encoding="utf-8")


def _add_profile(home: Path, name: str, text: str) -> Path:
    profile = home / "profiles" / name
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(text, encoding="utf-8")
    return profile


def _loaded_config() -> dict:
    from hermes_cli.config import load_config
    return load_config()


def _rbac_warnings(caplog) -> list:
    return [record for record in caplog.records
            if record.levelno >= logging.WARNING and "toolset_rbac" in record.getMessage()]


@pytest.fixture(autouse=True)
def _isolated_rbac_process_state(monkeypatch):
    """Clear process-wide RBAC log-dedupe sets so each test sees its own one WARN (I1)."""
    from gateway import toolset_access
    from hermes_cli import kanban_db_dispatch
    from tools import toolsets

    for module, name in ((toolset_access, "_rejected_local_policies"),
                         (toolsets, "_kanban_append_denied"),
                         (kanban_db_dispatch, "_rbac_spawn_denied_warned")):
        state = getattr(module, name, None)
        if isinstance(state, set):
            monkeypatch.setattr(module, name, set())


@pytest.fixture
def launch_home(tmp_path, monkeypatch):
    """Temp HERMES_HOME (launch profile) with HOME anchored to the same tmp tree."""
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return root


class _StubAgent:
    """Records the constructor kwargs and answers one empty turn."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def run_conversation(self, prompt, task_id=None):
        return {"completed": True, "api_calls": 0, "messages": [], "final_response": ""}


def _run_agent_cli(monkeypatch, caplog) -> _StubAgent:
    """Drive the real ``run_agent.main`` CLI entry with a stub agent; returns the built agent."""
    import run_agent

    monkeypatch.setattr("agent.ssl_verify.install_truststore", lambda: True)
    built: list = []

    class _Capture(_StubAgent):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            built.append(self)

    monkeypatch.setattr(run_agent, "AIAgent", _Capture)
    with caplog.at_level(logging.WARNING):
        run_agent.main(query="hi")
    assert len(built) == 1
    return built[0]


def _kanban_tool_names() -> set:
    from tools.toolsets import resolve_toolset
    names = set(resolve_toolset("kanban"))
    assert names, "the kanban toolset must resolve to tools"
    return names


def _ready_task(conn, kb, tmp_path, assignee: str) -> str:
    workspace = tmp_path / f"ws-{assignee}"
    workspace.mkdir(exist_ok=True)
    tid = kb.create_task(conn, title="rbac local", assignee=assignee,
                         workspace_kind="dir", workspace_path=str(workspace))
    kb.recompute_ready(conn)
    return tid


def _kanban_dispatch(home: Path, tmp_path, monkeypatch, caplog, spawn_fn=None):
    """One real dispatcher tick on an isolated board; returns (result, task, event kinds, popen calls)."""
    monkeypatch.chdir(tmp_path)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    kb.init_db()
    popen_calls: list = []

    class _FakeProc:
        pid = 31337

        def poll(self):
            return None

    def fake_popen(cmd, *args, **kwargs):
        popen_calls.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(kbd, "_live_worker_procs", {})
    with kbc.connect() as conn:
        tid = _ready_task(conn, kb, tmp_path, "elias")
        with caplog.at_level(logging.WARNING):
            result = kbd.dispatch_once(conn, spawn_fn=spawn_fn, dry_run=False)
        task = kb.get_task(conn, tid)
        kinds = [event.kind for event in kb.list_events(conn, tid)]
    return result, task, kinds, popen_calls


# -- Req 13: hermes serve / TUI without a login -------------------------------------------------


@pytest.mark.parametrize("source", ["tui", "gui"])
def test_serve_without_login_denies_with_one_warning(launch_home, caplog, source):
    """A serve/TUI session without a proven transport login is unverified: ``[]`` + one WARN,
    never the local OS-process owner that a ``subjects.local`` entry names (Req 4/13, I1)."""
    _write_config(launch_home, _config_text(local_role="owner", default_role="guest"))
    from gateway.session_policy import _resolve_toolsets
    with caplog.at_level(logging.WARNING):
        assert _resolve_toolsets({}, _loaded_config(), source, False) == set()
    assert len(_rbac_warnings(caplog)) == 1


def test_tui_agent_factory_without_login_is_empty(launch_home, monkeypatch, caplog):
    """The standalone TUI/serve agent factory cannot prove a login -> ``[]`` + one WARN even
    when ``subjects.local`` names an owner (Req 13, I1)."""
    _write_config(launch_home, _config_text(local_role="owner", default_role="guest"))
    from tui_gateway import agent_factory

    monkeypatch.setattr(agent_factory, "_load_enabled_toolsets_base",
                        lambda platform=None: ["terminal", "todo", "web"])
    subject = agent_factory._rbac_subject(None)
    assert subject.verified is False and subject.subject_id == ""
    assert subject.provenance == "dashboard-login"
    with caplog.at_level(logging.WARNING):
        assert agent_factory._load_enabled_toolsets("tui", auth_user_id=None) == []
    assert len(_rbac_warnings(caplog)) == 1


# -- Req 13: without an own subjects.local entry (CLI, batch, Kanban) ---------------------------


@pytest.mark.parametrize("variant", sorted(DENY_VARIANTS))
def test_cli_session_policy_denies_without_own_local_entry(launch_home, caplog, variant):
    """``hermes`` CLI sessions run through the local session policy with the OS-process
    subject; without its own ``subjects.local`` entry (foreign entry, ``default_role`` only, or
    none) the toolset set is empty and exactly one WARN is logged (Req 13, I1)."""
    _write_config(launch_home, _config_text(**DENY_VARIANTS[variant]))
    from gateway.session_policy import _resolve_toolsets
    with caplog.at_level(logging.WARNING):
        assert _resolve_toolsets({}, _loaded_config(), "cli", False) == set()
    assert len(_rbac_warnings(caplog)) == 1


@pytest.mark.parametrize("variant", sorted(DENY_VARIANTS))
def test_run_agent_cli_starts_with_no_toolsets_without_local_entry(
        launch_home, monkeypatch, caplog, variant):
    """``run_agent.main`` (the direct CLI entry) starts with ``[]`` and one WARN, and binds the
    OS-process subject + policy to the agent (Req 13, I1)."""
    _write_config(launch_home, _config_text(**DENY_VARIANTS[variant]))
    agent = _run_agent_cli(monkeypatch, caplog)
    assert agent.kwargs["enabled_toolsets"] == []
    assert len(_rbac_warnings(caplog)) == 1
    assert agent._rbac_subject == _os_process_subject()
    assert agent._toolset_policy is not None


@pytest.mark.parametrize("variant", sorted(DENY_VARIANTS))
def test_batch_aborts_without_local_entry_before_any_agent(
        launch_home, tmp_path, monkeypatch, caplog, variant):
    """Without an own ``subjects.local`` entry a batch aborts before any ``AIAgent`` or worker
    pool exists: RuntimeError naming ``subjects.local`` + one WARN (Req 13, I1)."""
    _write_config(launch_home, _config_text(**DENY_VARIANTS[variant]))
    import batch_runner

    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(json.dumps({"prompt": "hi"}) + "\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    runner = batch_runner.BatchRunner(dataset_file=str(dataset), batch_size=1,
                                      run_name="rbac-local-d7", num_workers=1)
    built: list = []
    pools: list = []
    monkeypatch.setattr(batch_runner, "AIAgent", lambda **kw: built.append(kw) or _StubAgent(**kw))
    monkeypatch.setattr(batch_runner, "Pool", lambda *a, **k: pools.append((a, k)))
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="subjects.local") as excinfo:
            runner.run()
    assert built == [], "no AIAgent may be constructed after the deny"
    assert pools == [], "the batch aborts before any worker pool starts"
    assert current_os_subject_id() in str(excinfo.value)
    assert len(_rbac_warnings(caplog)) == 1


@pytest.mark.parametrize("variant", sorted(DENY_VARIANTS))
def test_kanban_dispatcher_spawns_no_worker_without_local_entry(
        launch_home, tmp_path, monkeypatch, caplog, variant):
    """The dispatcher spawns nothing for an assignee profile with active gating and no own
    ``subjects.local`` entry: no ``subprocess.Popen``, no claim, the card stays ``ready`` with
    no failure count, one WARN (Req 13, I1)."""
    _write_config(launch_home, "{}")
    _add_profile(launch_home, "elias", _config_text(**DENY_VARIANTS[variant]))
    result, task, kinds, popen_calls = _kanban_dispatch(launch_home, tmp_path, monkeypatch, caplog)
    assert popen_calls == [], "no worker process may be spawned"
    assert result.spawned == []
    assert result.skipped_rbac == [task.id]
    assert task.status == "ready" and task.consecutive_failures == 0
    assert task.claim_lock is None and "claimed" not in kinds
    assert kinds.count("skipped_rbac") == 1
    assert len(_rbac_warnings(caplog)) == 1
    from hermes_cli.kanban_db_dispatch import describe_suppression
    assert "rbac_denied=1" in describe_suppression([result])


def test_kanban_rbac_deny_event_is_written_once_across_ticks(
        launch_home, tmp_path, monkeypatch, caplog):
    """D7-8-N3: two dispatch ticks over the same RBAC denial write the ``skipped_rbac`` card
    event once (not per tick), spawn nothing, claim nothing and leave the failure counter
    unchanged (I1)."""
    _write_config(launch_home, "{}")
    _add_profile(launch_home, "elias", _config_text())
    monkeypatch.chdir(tmp_path)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd

    kb.init_db()
    monkeypatch.setattr(kbd, "_live_worker_procs", {})
    spawned: list = []

    def fake_spawn(task, workspace, board=None):
        spawned.append(task.id)
        return 31337

    with kbc.connect() as conn:
        tid = _ready_task(conn, kb, tmp_path, "elias")
        with caplog.at_level(logging.WARNING):
            first = kbd.dispatch_once(conn, spawn_fn=fake_spawn, dry_run=False)
            second = kbd.dispatch_once(conn, spawn_fn=fake_spawn, dry_run=False)
        events = kb.list_events(conn, tid)
        task = kb.get_task(conn, tid)
    rbac_events = [event for event in events if event.kind == "skipped_rbac"]
    assert first.skipped_rbac == [tid] and second.skipped_rbac == [tid]
    assert len(rbac_events) == 1, "one skipped_rbac event for the denial, not one per tick"
    assert rbac_events[0].payload == {"assignee": "elias"}
    assert spawned == [] and first.spawned == [] and second.spawned == []
    assert task.status == "ready" and task.consecutive_failures == 0
    assert task.claim_lock is None and "claimed" not in [e.kind for e in events]
    assert len(_rbac_warnings(caplog)) == 1, "one WARN per (profile, OS subject) denial"


def test_broken_rbac_block_keeps_the_batch_closed(launch_home, tmp_path, monkeypatch, caplog):
    """A present-but-invalid ``toolset_rbac`` block is active gating (deny), never "off":
    the batch aborts and the loader's rejection is the one WARN (Req 3, I1)."""
    _write_config(launch_home, "toolset_rbac:\n  toolset_roles:\n    owner: [\"*\"]\n"
                              "  bogus_key: 1\n")
    import batch_runner

    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(json.dumps({"prompt": "hi"}) + "\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    runner = batch_runner.BatchRunner(dataset_file=str(dataset), batch_size=1,
                                      run_name="rbac-local-broken", num_workers=1)
    built: list = []
    monkeypatch.setattr(batch_runner, "AIAgent", lambda **kw: built.append(kw) or _StubAgent(**kw))
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="subjects.local"):
            runner.run()
    assert built == []
    assert len(_rbac_warnings(caplog)) == 1


def test_rejected_local_policy_warns_once_per_profile_home(launch_home, caplog):
    """D7-8-N4/I1: the rejected-block dedupe is keyed by the active profile home, so two
    multiplexed profiles with the identical invalid block each get their one WARN, and a
    repeated read in the same profile does not warn again."""
    _write_config(launch_home, "{}")
    broken = "toolset_rbac:\n  toolset_roles:\n    owner: [\"*\"]\n  bogus_key: 1\n"
    first = _add_profile(launch_home, "elias", broken)
    second = _add_profile(launch_home, "mara", broken)
    from gateway.toolset_access import local_surface_policy
    from hermes_cli.kanban_db_dispatch import _worker_profile_scope

    with _worker_profile_scope(str(first)):
        with caplog.at_level(logging.WARNING):
            assert local_surface_policy().invalid is True
        assert len(_rbac_warnings(caplog)) == 1
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert local_surface_policy().invalid is True
        assert _rbac_warnings(caplog) == [], "same profile, same block: no second WARN"

    caplog.clear()
    with _worker_profile_scope(str(second)):
        with caplog.at_level(logging.WARNING):
            assert local_surface_policy().invalid is True
        assert len(_rbac_warnings(caplog)) == 1, "a second profile gets its own one WARN"


# -- Req 5: with an own subjects.local entry, the role filters the local surfaces --------------


def test_local_surface_subject_is_the_verified_os_process_identity(launch_home):
    """The local-surface subject is the running OS process user: verified, provenance
    ``os-process`` (design §2) — never a role by itself."""
    from gateway.toolset_access import local_surface_subject
    assert local_surface_subject() == _os_process_subject()


@pytest.mark.parametrize(("local_role", "expected"), [
    ("member", {"web", "todo"}),
    ("owner", {"web", "terminal", "todo"}),
])
def test_cli_session_policy_is_filtered_by_the_local_role(launch_home, caplog, local_role, expected):
    """With an explicit ``subjects.local`` entry the role cuts the CLI base toolsets (and
    never widens them); no WARN on the allowed path (Req 5, 13)."""
    _write_config(launch_home, _config_text(local_role=local_role))
    from gateway.session_policy import _resolve_toolsets
    with caplog.at_level(logging.WARNING):
        toolsets = _resolve_toolsets({}, _loaded_config(), "cli", False)
    assert toolsets == expected
    assert _rbac_warnings(caplog) == []


@pytest.mark.parametrize(("local_role", "expected"), [
    ("member", {"web", "todo"}),
    ("owner", None),
])
def test_run_agent_cli_toolsets_are_filtered_by_the_local_role(
        launch_home, monkeypatch, caplog, local_role, expected):
    """``run_agent.main`` applies the ``subjects.local`` role: member keeps only role-allowed
    toolsets, owner keeps every known toolset (Req 5, 13)."""
    _write_config(launch_home, _config_text(local_role=local_role))
    agent = _run_agent_cli(monkeypatch, caplog)
    enabled = agent.kwargs["enabled_toolsets"]
    if expected is None:
        from tools.toolsets import get_all_toolsets
        assert set(enabled) == set(get_all_toolsets())
    else:
        assert set(enabled) == expected
        assert "terminal" not in enabled and "kanban" not in enabled
    assert agent._rbac_subject == _os_process_subject()
    assert _rbac_warnings(caplog) == []


def _batch_stub(monkeypatch) -> list:
    import batch_runner

    built: list = []

    class _BatchStub(_StubAgent):
        def _convert_to_trajectory_format(self, messages, prompt, completed):
            return [{"role": "assistant", "content": "ok"}]

        def close(self):
            pass

    def _make(**kwargs):
        agent = _BatchStub(**kwargs)
        built.append(agent)
        return agent

    monkeypatch.setattr(batch_runner, "AIAgent", _make)
    return built


def _batch_config() -> dict:
    return {"model": "test-model", "max_iterations": 1, "distribution": "default",
            "verbose": False, "log_prefix_chars": 20, "platform": "batch"}


@pytest.mark.parametrize(("local_role", "expected"), [
    ("member", ["web"]),
    ("owner", ["web", "vision", "image_gen", "terminal", "file", "browser"]),
])
def test_batch_toolsets_are_cut_by_the_local_role(launch_home, monkeypatch, caplog, local_role, expected):
    """The sampled distribution is cut by the ``subjects.local`` role: member keeps ``web``
    only (the role's ``todo`` is not in the sample and the role never widens); owner keeps the
    full sample (Req 5, 13)."""
    _write_config(launch_home, _config_text(local_role=local_role))
    import batch_runner
    built = _batch_stub(monkeypatch)
    with caplog.at_level(logging.WARNING):
        result = batch_runner._process_single_prompt(0, {"prompt": "hi"}, 1, _batch_config())
    assert result["success"] is True
    agent = built[0]
    assert agent.kwargs["enabled_toolsets"] == expected
    assert agent._rbac_subject == _os_process_subject()
    assert agent._toolset_policy is not None
    assert _rbac_warnings(caplog) == []


@pytest.mark.parametrize(("local_role", "expected"), [
    ("member", ["todo", "web"]),
    ("owner", ["terminal", "todo", "web"]),
])
def test_worker_profile_seam_is_cut_by_the_local_role(launch_home, caplog, local_role, expected):
    """The dispatcher-side worker seam (assigned profile scope + local surface policy) sees
    the role's view of the profile's CLI toolsets: member keeps the role's toolsets, owner the
    full CLI selection (Req 5, 13, I3)."""
    from gateway.toolset_access import local_surface_policy, local_surface_toolsets
    from hermes_cli.config import load_config
    from hermes_cli.kanban_db_dispatch import _worker_profile_scope
    from tools.toolsets import _get_platform_tools

    profile = _add_profile(launch_home, "elias", _config_text(local_role=local_role))
    with _worker_profile_scope(str(profile)):
        cfg = load_config()
        policy = local_surface_policy()
        with caplog.at_level(logging.WARNING):
            toolsets = local_surface_toolsets(policy, sorted(_get_platform_tools(cfg, "cli")))
    assert policy is not None and policy.invalid is False
    assert toolsets == expected
    assert _rbac_warnings(caplog) == []


@pytest.mark.parametrize(("local_role", "foreign_local", "appended"), [
    (None, None, False),
    (None, FOREIGN_SUBJECT, False),
    ("member", None, False),
    ("owner", None, True),
])
def test_kanban_lifecycle_append_only_when_the_role_permits_it(
        launch_home, monkeypatch, caplog, local_role, foreign_local, appended):
    """The dispatcher-worker ``kanban`` lifecycle handoff is appended only when the OS
    process's own ``subjects.local`` role permits the toolset (I3: the append never widens a
    non-owner role — ``kanban`` is not in the non-owner allowlist)."""
    _write_config(launch_home, _config_text(local_role=local_role, foreign_local=foreign_local))
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_rbac_append")
    from tools.toolsets import _select_tool_names
    kanban_tools = _kanban_tool_names()
    with caplog.at_level(logging.WARNING):
        tools = _select_tool_names(["web"], None, True)
    if appended:
        assert kanban_tools <= tools
        assert _rbac_warnings(caplog) == []
    else:
        assert not (kanban_tools & tools)
        assert len(_rbac_warnings(caplog)) == 1


# Dispatcher-owned worker whose launch policy already carries ``kanban`` (managed worker path:
# gateway/session_kanban.py OR-t the toolset into the policy) - the gate must cut it (B1).
WORKER_KANBAN_SELECTION_CASES = {
    "member": ({"local_role": "member"}, False),
    "owner": ({"local_role": "owner"}, True),
    "no_block": (None, True),
    **{name: (kwargs, False) for name, kwargs in DENY_VARIANTS.items()},
}


@pytest.mark.parametrize("variant", sorted(WORKER_KANBAN_SELECTION_CASES))
def test_kanban_gate_cuts_the_worker_selection_when_the_role_forbids_it(
        launch_home, monkeypatch, caplog, variant):
    """B1 regression: a dispatcher-owned worker whose toolset list already names ``kanban``
    (the managed worker's launch policy) keeps the kanban tools only when its own
    ``subjects.local`` role permits the toolset; otherwise ``kanban`` is removed from the
    selection with exactly one WARN, and without a ``toolset_rbac`` block it stays (I3, I4)."""
    config_kwargs, kept = WORKER_KANBAN_SELECTION_CASES[variant]
    _write_config(launch_home, _no_gating_text() if config_kwargs is None else _config_text(**config_kwargs))
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_rbac_worker")
    from tools.toolsets import _select_tool_names
    kanban_tools = _kanban_tool_names()
    with caplog.at_level(logging.WARNING):
        tools = _select_tool_names(["web", "kanban"], None, True)
    assert "web_search" in tools, "the other selected toolsets survive the cut"
    if kept:
        assert kanban_tools <= tools
        assert _rbac_warnings(caplog) == []
    else:
        assert not (kanban_tools & tools)
        assert len(_rbac_warnings(caplog)) == 1


@pytest.mark.parametrize("context_kind", ["delegate_child", "non_dispatcher_owned"])
def test_kanban_gate_leaves_non_dispatcher_contexts_untouched(
        launch_home, monkeypatch, caplog, context_kind):
    """The cut touches only the dispatcher-owned worker: a delegate_task child or a cron job
    fired in-process from a worker keeps the ``kanban`` its caller selected (I3)."""
    from agent import delegation_context
    from tools.toolsets import _select_tool_names

    contexts = {"delegate_child": delegation_context.delegated_child_context,
                "non_dispatcher_owned": delegation_context.non_dispatcher_owned_context}
    _write_config(launch_home, _config_text(local_role="member"))
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_rbac_child")
    kanban_tools = _kanban_tool_names()
    with caplog.at_level(logging.WARNING), contexts[context_kind]():
        tools = _select_tool_names(["web", "kanban"], None, True)
    assert kanban_tools <= tools
    assert _rbac_warnings(caplog) == []


def test_kanban_spawns_a_worker_when_the_local_entry_exists(launch_home, tmp_path, monkeypatch, caplog):
    """An own ``subjects.local`` entry lets the dispatcher spawn the worker: the card is
    claimed and the spawn ran (Req 5)."""
    _write_config(launch_home, "{}")
    _add_profile(launch_home, "elias", _config_text(local_role="member"))
    spawned: list = []

    def fake_spawn(task, workspace, board=None):
        spawned.append(task.id)
        return 4242

    result, task, _kinds, popen_calls = _kanban_dispatch(
        launch_home, tmp_path, monkeypatch, caplog, spawn_fn=fake_spawn)
    assert spawned == [task.id]
    assert [t for t, _a, _w in result.spawned] == [task.id]
    assert result.skipped_rbac == []
    assert task.status == "running"
    assert popen_calls == []
    assert _rbac_warnings(caplog) == []


# -- Req 4 / I5: manipulated, stale or claimed identities never grant local access --------------


def test_local_access_ignores_principal_subject_claims(launch_home, caplog):
    """``principal_subject`` is an ACP-only channel: a local (CLI) session never gains access
    from it, even when it names a subject that holds a ``subjects.local`` owner entry (I5)."""
    _write_config(launch_home, _config_text(foreign_local=FOREIGN_SUBJECT, default_role="guest"))
    from gateway.session_policy import _resolve_toolsets
    claim = f"local:{FOREIGN_SUBJECT}"
    with caplog.at_level(logging.WARNING):
        assert _resolve_toolsets({}, _loaded_config(), "cli", False, principal_subject=claim) == set()
    assert len(_rbac_warnings(caplog)) == 1

    _write_config(launch_home, _config_text(local_role="member"))
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _resolve_toolsets({}, _loaded_config(), "cli", False, principal_subject=claim) == {"web", "todo"}
    assert _rbac_warnings(caplog) == []


def test_local_subject_never_reads_host_owner_or_principal_subject(launch_home, monkeypatch):
    """The local subject is the running OS user only: a claimed host-owner/principal subject
    neither replaces it nor gains access through its ``subjects.local`` entry (I5)."""
    from gateway import owner_identity, session_worker_reservation
    from gateway.toolset_access import local_surface_entry, local_surface_policy, local_surface_subject

    claim = f"local:{FOREIGN_SUBJECT}"
    monkeypatch.setattr(owner_identity, "host_owner_subject", lambda: claim)
    monkeypatch.setattr(session_worker_reservation, "owner_worker_subject", lambda: claim)
    _write_config(launch_home, _config_text(foreign_local=FOREIGN_SUBJECT, default_role="guest"))
    subject = local_surface_subject()
    assert subject == _os_process_subject() and subject.subject_id != claim
    policy = local_surface_policy()
    assert local_surface_entry(policy, subject) is None


# -- I4: without a toolset_rbac block every local surface behaves exactly as today -------------


def test_without_block_cli_and_run_agent_keep_every_toolset(launch_home, monkeypatch, caplog):
    """No ``toolset_rbac`` block: the CLI session policy and ``run_agent.main`` keep today's
    toolset resolution (platform CLI set / unrestricted) with no WARN (I4)."""
    _write_config(launch_home, _no_gating_text())
    from gateway.session_policy import _resolve_toolsets
    with caplog.at_level(logging.WARNING):
        assert _resolve_toolsets({}, _loaded_config(), "cli", False) == {"web", "terminal", "todo"}
    agent = _run_agent_cli(monkeypatch, caplog)
    assert agent.kwargs["enabled_toolsets"] is None
    assert not hasattr(agent, "_toolset_policy")
    assert _rbac_warnings(caplog) == []


def test_without_block_batch_runs_the_sampled_distribution(launch_home, tmp_path, monkeypatch, caplog):
    """No block: the batch worker runs the prompt with the full sampled distribution and
    constructs no RBAC policy (I4)."""
    _write_config(launch_home, _no_gating_text())
    import batch_runner
    built = _batch_stub(monkeypatch)
    with caplog.at_level(logging.WARNING):
        summary = batch_runner._process_batch_worker(
            (1, [(0, {"prompt": "hi"})], tmp_path, set(), _batch_config()))
    assert summary["processed"] == 1
    agent = built[0]
    assert agent.kwargs["enabled_toolsets"] == [
        "web", "vision", "image_gen", "terminal", "file", "browser"]
    assert not hasattr(agent, "_toolset_policy")
    assert _rbac_warnings(caplog) == []


def test_without_block_kanban_spawns_and_keeps_pin_and_append(
        launch_home, tmp_path, monkeypatch, caplog):
    """No block: the dispatcher spawns, the worker pin is unchanged, the ``kanban`` append
    stays, and nothing is warned (I4)."""
    _write_config(launch_home, "{}")
    profile = _add_profile(launch_home, "elias", _no_gating_text())
    from hermes_cli.kanban_db_dispatch import _resolve_worker_cli_toolsets
    from tools.toolsets import _select_tool_names

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_rbac_append")
    kanban_tools = _kanban_tool_names()
    with caplog.at_level(logging.WARNING):
        tools = _select_tool_names(["web"], None, True)
    assert kanban_tools <= tools
    assert _resolve_worker_cli_toolsets(str(profile)) == ["terminal", "todo", "web"]

    def fake_spawn(task, workspace, board=None):
        return 4242

    result, task, _kinds, popen_calls = _kanban_dispatch(
        launch_home, tmp_path, monkeypatch, caplog, spawn_fn=fake_spawn)
    assert [t for t, _a, _w in result.spawned] == [task.id]
    assert getattr(result, "skipped_rbac", []) == []  # absent before D7-1 = nothing skipped
    assert popen_calls == []
    assert _rbac_warnings(caplog) == []
