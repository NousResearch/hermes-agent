"""Stage D part 3b: owner gates for the remaining second-path control surfaces.

The D2 review (debuggy) left four surfaces reachable without an owner check, plus the
slash worker lane:

* B1 — ``cli.exec`` (``python -m hermes_cli.main`` headless: config/tools/vault/skills
  verbs run as the gateway's OS user, around the gated config.set / tools.configure /
  shell.exec surfaces) in ``tui_gateway/methods_tools.py``;
* B2 — ``profiles.create`` / ``profiles.configure`` (SOUL.md, model/provider pin,
  disabled_skills, platform_toolsets and MCP toggles for any named profile) in
  ``tui_gateway/methods_profiles.py``;
* B3 — ``mcp.servers.add`` / ``set_api_key`` / ``remove`` (mcp_servers config + .env
  tokens: credential and stdio code-execution surface) in ``tui_gateway/methods_tools.py``;
* B5 — the slash worker lane: ``_dispatch_quick`` type=exec (shell outside shell.exec)
  and the worker subprocess commands whose CLI handler persists profile config, session
  state or capabilities (``/personality X``, ``/model`` persist forms, ``/yolo``, the
  display/behavior toggles ``/skin``, ``/verbose`` focus, ``/statusbar battery|indicator``,
  ``/reasoning --global``/display toggles, ``/fast --global``, ``/wake``, ``/pet``,
  ``/busy``, ``/autoprune``, ``/timestamps``, ``/footer``, the capability writes
  ``/tools disable|enable``, ``/skills`` hub writes (incl. ``tap add|remove``), ``/plugins
  update|auto-update``, the write-approval gate flips ``/memory|/skills approval``,
  the ``/mcp`` manager and ``/login`` (auth store + model-route settle)).

Invariants exercised here (operator addendum 31.12.2026):

* I1 fail-closed: missing, unverified or forged identity -> deny + exactly one WARN;
  an unreadable or invalid policy denies as well.
* I2 central core: every decision comes from ``gateway.toolset_access.is_owner``.
* I3 no bypass: the gate sits before the first dispatch/side effect on each surface.
* I4 compatibility: without a ``toolset_rbac`` block every surface behaves exactly as today.
* I5 no asserted identity: caller-supplied fields and OS/host stamps never count.
"""

import json
import logging
import threading
from types import SimpleNamespace

import pytest

import tui_gateway.server as srv
from gateway.toolset_access import AccessSubject
from tui_gateway.transport import bind_transport, reset_transport

LOGIN = 'auth:v1:["basic","hermes","frank"]'
MEMBER_LOGIN = 'auth:v1:["basic","hermes","bob"]'
OWNER_MSG = "Restricted to the owner while a toolset_rbac policy is active."


def _rbac_config():
    return {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web"]},
            "subjects": {"tui": {LOGIN: "owner", MEMBER_LOGIN: "member"}},
            "default_role": "member",
        }
    }


def _warnings(caplog):
    return [r for r in caplog.records
            if r.levelno >= logging.WARNING and "toolset_rbac" in r.getMessage()]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    h = tmp_path / ".hermes"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    return h


@pytest.fixture
def gating_on(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: _rbac_config())


@pytest.fixture
def gating_off(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: {})


def _as(identity):
    return SimpleNamespace(auth_identity=identity)


def _login(transport):
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        token = bind_transport(transport)
        try:
            yield transport
        finally:
            reset_transport(token)
    return _ctx()


def _call(method, rid=1, **params):
    return srv._methods[method](rid, params)


def _session(sid, auth_user_id=None, **extra):
    return {"session_key": sid, "auth_user_id": auth_user_id, "profile_home": None,
            "running": False, "transport": None, "agent": None, "slash_worker": None,
            "history_lock": threading.RLock(), **extra}


def _as_owner():
    return _as({"user_id": "frank", "provider": "basic", "issuer": "hermes"})


def _as_member():
    return _as({"user_id": "bob", "provider": "basic", "issuer": "hermes"})


def _as_login(login):
    """A transport whose server-minted identity is the canonical login string *login*."""
    from gateway.session_identity import parse_authenticated_subject

    provider, issuer, user = parse_authenticated_subject(login)
    return _as({"user_id": user, "provider": provider, "issuer": issuer})


def _fake_worker():
    return SimpleNamespace(run=lambda command: "worker ran", pop_seed=lambda: "", close=lambda: None)


def _two_home_policies(home, tmp_path, *, launch_role: str, profile_role: str):
    """Two real homes with contradicting toolset_rbac policies: the launch home (``home``, the
    ``HERMES_HOME`` of the process) and the named profile ``p-b`` under its profiles root (so the
    /api/ws ticket routing resolves it like a real secondary profile). Returns the secondary home."""
    def _policy(role: str) -> dict:
        return {"toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web"]},
            "subjects": {"tui": {LOGIN: role}},
            "default_role": "member",
        }}

    secondary = home / "profiles" / "p-b"
    secondary.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(json.dumps(_policy(launch_role)), encoding="utf-8")
    (secondary / "config.yaml").write_text(json.dumps(_policy(profile_role)), encoding="utf-8")
    return secondary


# --- B1: cli.exec ---------------------------------------------------------------------------

def test_cli_exec_without_login_is_denied(gating_on, caplog):
    with caplog.at_level(logging.WARNING):
        out = _call("cli.exec", argv=["config", "set", "theme", "dark"])
    assert out["error"]["code"] == 4035 and out["error"]["message"] == OWNER_MSG
    assert len(_warnings(caplog)) == 1


def test_cli_exec_non_owner_is_denied(gating_on, caplog):
    with _login(_as_member()), caplog.at_level(logging.WARNING):
        out = _call("cli.exec", argv=["config", "set", "theme", "dark"])
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_cli_exec_owner_passes_the_gate(gating_on, caplog):
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = _call("cli.exec", argv=[])
    # The gate let the owner through to the body's own blocklist: a bare argv stays
    # blocked as a UX hint, but with ``blocked: True`` — never the owner-only refusal.
    assert "result" in out and out["result"]["blocked"] is True
    assert _warnings(caplog) == []


def test_cli_exec_gating_off_keeps_the_blocklist(gating_off):
    out = _call("cli.exec", argv=[])
    assert out["result"]["blocked"] is True


def test_cli_exec_decides_through_the_central_policy_core(gating_on, monkeypatch):
    import gateway.toolset_access as core

    seen = []
    real = core.is_owner

    def spy(policy, subject):
        seen.append(subject)
        return real(policy, subject)

    monkeypatch.setattr(core, "is_owner", spy)
    monkeypatch.setattr(core, "is_owner", lambda policy, subject: (seen.append(subject), real(policy, subject))[1])
    with _login(_as_owner()):
        _call("cli.exec", argv=[])
    assert len(seen) == 1 and seen[0].surface == "tui" and seen[0].verified is True

    seen.clear()
    monkeypatch.setattr(core, "is_owner", lambda policy, subject: (seen.append(subject), False)[1])
    with _login(_as_member()):
        out = _call("cli.exec", argv=["config", "set", "theme", "dark"])
    assert out["error"]["code"] == 4035 and seen[0].subject_id == MEMBER_LOGIN


def test_cli_exec_caller_supplied_identity_never_counts(gating_on, caplog):
    forged = {
        "argv": ["config", "set", "theme", "dark"], "user_id": LOGIN, "auth_user_id": LOGIN,
        "subject": LOGIN, "principal_subject": LOGIN, "host_owner_subject": LOGIN,
        "headers": {"X-User": LOGIN, "X-Forwarded-User": LOGIN},
    }
    with caplog.at_level(logging.WARNING):
        out = srv._methods["cli.exec"](1, forged)
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


# --- B2: profiles.create / profiles.configure ------------------------------------------------

@pytest.fixture
def named_profile(tmp_path, monkeypatch):
    """A real profile dir the RPC's ``_resolve_profile`` resolves."""
    root = tmp_path / "profiles" / "p-test"
    root.mkdir(parents=True)
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: str(root))
    return root


@pytest.fixture
def refuse_provision(monkeypatch):
    """``provision_profile`` refuses: the create body ran, the profile was not made."""
    called = []

    def _boom(request):
        called.append(request)
        raise ValueError("provision refused (test)")

    monkeypatch.setattr("hermes_cli.profile_provision.provision_profile", _boom)
    return called


def test_profiles_create_without_login_is_denied(gating_on, caplog):
    with caplog.at_level(logging.WARNING):
        out = _call("profiles.create", name="p-new")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_profiles_create_non_owner_is_denied(gating_on, caplog):
    with _login(_as_member()), caplog.at_level(logging.WARNING):
        out = _call("profiles.create", name="p-new")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_profiles_create_owner_passes_the_gate(gating_on, refuse_provision, caplog):
    # ValueError is a CREATE_REFUSALS kind: the body ran and answered 4062 "refused create".
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = _call("profiles.create", name="p-new")
    assert out["error"]["code"] == 4062 and "provision refused" in out["error"]["message"]
    assert refuse_provision and refuse_provision[0].name == "p-new"
    assert _warnings(caplog) == []


def test_profiles_create_gating_off_is_unchanged(gating_off, refuse_provision):
    out = _call("profiles.create", name="p-new")
    assert out["error"]["code"] == 4062


def test_profiles_configure_without_login_is_denied(gating_on, named_profile, caplog):
    with caplog.at_level(logging.WARNING):
        out = _call("profiles.configure", name="p-test")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_profiles_configure_non_owner_session_is_denied(gating_on, named_profile, caplog, monkeypatch):
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with _login(_as_login(MEMBER_LOGIN)), caplog.at_level(logging.WARNING):
        out = _call("profiles.configure", name="p-test", session_id="s-bob")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_profiles_configure_owner_passes_the_gate(gating_on, named_profile, caplog):
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = _call("profiles.configure", name="p-test")
    assert "result" in out and out["result"]["ok"] is True
    assert _warnings(caplog) == []


def test_profiles_configure_gating_off_is_unchanged(gating_off, named_profile):
    out = _call("profiles.configure", name="p-test")
    assert out["result"]["ok"] is True


def test_profiles_configure_forged_session_stamp_is_denied(gating_on, named_profile, caplog, monkeypatch):
    monkeypatch.setitem(srv._sessions, "s-x", _session("s-x", "sid:S-1-5-21-1000"))
    peer = SimpleNamespace(auth_identity={"user_id": "sid:S-1-5-21-1000", "provider": "local"})
    with _login(peer), caplog.at_level(logging.WARNING):
        out = _call("profiles.configure", name="p-test", session_id="s-x")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_profiles_configure_decides_through_the_central_policy_core(gating_on, named_profile, monkeypatch):
    import gateway.toolset_access as core

    seen = []
    real = core.is_owner
    monkeypatch.setattr(core, "is_owner", lambda policy, subject: (seen.append(subject), real(policy, subject))[1])
    with _login(_as_owner()):
        _call("profiles.configure", name="p-test")
    assert len(seen) == 1 and seen[0].surface == "tui" and seen[0].subject_id == LOGIN

    seen.clear()
    monkeypatch.setattr(core, "is_owner", lambda policy, subject: (seen.append(subject), False)[1])
    with _login(_as_member()):
        out = _call("profiles.configure", name="p-test")
    assert out["error"]["code"] == 4035 and seen[0].subject_id == MEMBER_LOGIN


# --- B3: mcp.servers.add / set_api_key / remove ------------------------------------------------

def test_mcp_add_without_login_is_denied(gating_on, caplog):
    with caplog.at_level(logging.WARNING):
        out = _call("mcp.servers.add", name="srv-x", config={"url": "https://example.invalid/mcp"})
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_mcp_add_non_owner_is_denied_before_any_write(gating_on, caplog, monkeypatch):
    wrote = []
    monkeypatch.setattr("hermes_cli.mcp_config._save_mcp_server", lambda *a, **k: wrote.append(a) or True)
    with _login(_as_member()), caplog.at_level(logging.WARNING):
        out = _call("mcp.servers.add", name="srv-x", config={"url": "https://example.invalid/mcp"})
    assert out["error"]["code"] == 4035
    assert wrote == []
    assert len(_warnings(caplog)) == 1


def test_mcp_add_owner_passes_the_gate(gating_on, caplog):
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = _call("mcp.servers.add", name="srv-x", preset="no-such-preset")
    assert out["error"]["code"] == 4063 and "Unknown MCP preset" in out["error"]["message"]
    assert _warnings(caplog) == []


def test_mcp_add_gating_off_is_unchanged(gating_off):
    out = _call("mcp.servers.add", name="srv-x", preset="no-such-preset")
    assert out["error"]["code"] == 4063


def test_mcp_set_api_key_non_owner_is_denied(gating_on, caplog):
    with _login(_as_member()), caplog.at_level(logging.WARNING):
        out = _call("mcp.servers.set_api_key", name="srv-x", value="tok")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_mcp_set_api_key_owner_passes_the_gate(gating_on, caplog):
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = _call("mcp.servers.set_api_key", name="srv-x", value="tok")
    # The gate let the owner through to the body's own not-found check: no .env write.
    assert out["error"]["code"] == 4064 and "not found" in out["error"]["message"]
    assert _warnings(caplog) == []


def test_mcp_set_api_key_gating_off_is_unchanged(gating_off):
    out = _call("mcp.servers.set_api_key", name="srv-x", value="tok")
    assert out["error"]["code"] == 4064


def test_mcp_remove_non_owner_is_denied(gating_on, caplog, monkeypatch):
    removed = []
    monkeypatch.setattr("hermes_cli.mcp_config._remove_mcp_server", lambda name: removed.append(name) or True)
    with _login(_as_member()), caplog.at_level(logging.WARNING):
        out = _call("mcp.servers.remove", name="srv-x")
    assert out["error"]["code"] == 4035
    assert removed == []
    assert len(_warnings(caplog)) == 1


def test_mcp_remove_owner_passes_the_gate(gating_on, caplog):
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = _call("mcp.servers.remove", name="srv-x")
    assert out["error"]["code"] == 4064 and "not found" in out["error"]["message"]
    assert _warnings(caplog) == []


def test_mcp_remove_gating_off_is_unchanged(gating_off):
    out = _call("mcp.servers.remove", name="srv-x")
    assert out["error"]["code"] == 4064


def test_mcp_add_decides_through_the_central_policy_core(gating_on, monkeypatch):
    import gateway.toolset_access as core

    seen = []
    real = core.is_owner
    monkeypatch.setattr(core, "is_owner", lambda policy, subject: (seen.append(subject), real(policy, subject))[1])
    with _login(_as_owner()):
        _call("mcp.servers.add", name="srv-x", preset="no-such-preset")
    assert len(seen) == 1 and seen[0].surface == "tui" and seen[0].subject_id == LOGIN


def test_mcp_add_caller_supplied_identity_never_counts(gating_on, caplog):
    forged = {
        "name": "srv-x", "config": {"url": "https://example.invalid/mcp"}, "user_id": LOGIN,
        "auth_user_id": LOGIN, "subject": LOGIN, "principal_subject": LOGIN,
        "headers": {"X-User": LOGIN, "X-Forwarded-User": LOGIN},
    }
    with caplog.at_level(logging.WARNING):
        out = srv._methods["mcp.servers.add"](1, forged)
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


# --- B5a: _dispatch_quick type=exec -----------------------------------------------------------

_QUICK_CFG = {"quick_commands": {"runthing": {"type": "exec", "command": "echo ok"}}}


@pytest.fixture
def quick_exec(monkeypatch):
    monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective", lambda *a, **k: dict(_QUICK_CFG))
    monkeypatch.setattr("hermes_cli.profiles_run_elsewhere.run_elsewhere_refusal", lambda: None)


def test_dispatch_quick_exec_non_owner_is_denied(gating_on, quick_exec, caplog, monkeypatch):
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with _login(_as_member()), caplog.at_level(logging.WARNING):
        out = srv._dispatch_quick(1, {"session_id": "s-bob"}, srv._sessions["s-bob"], "runthing", "")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_dispatch_quick_exec_owner_runs(gating_on, quick_exec, caplog, monkeypatch):
    monkeypatch.setitem(srv._sessions, "s-frank", _session("s-frank", LOGIN))
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = srv._dispatch_quick(1, {"session_id": "s-frank"}, srv._sessions["s-frank"], "runthing", "")
    assert "result" in out and out["result"]["type"] == "exec"
    assert _warnings(caplog) == []


def test_dispatch_quick_exec_gating_off_is_unchanged(gating_off, quick_exec):
    out = srv._dispatch_quick(1, {}, None, "runthing", "")
    assert "result" in out and out["result"]["type"] == "exec"


def test_dispatch_quick_decides_through_the_central_policy_core(gating_on, quick_exec, monkeypatch):
    import gateway.toolset_access as core

    seen = []
    real = core.is_owner
    monkeypatch.setattr(core, "is_owner", lambda policy, subject: (seen.append(subject), real(policy, subject))[1])
    monkeypatch.setitem(srv._sessions, "s-frank", _session("s-frank", LOGIN))
    with _login(_as_owner()):
        srv._dispatch_quick(1, {"session_id": "s-frank"}, srv._sessions["s-frank"], "runthing", "")
    assert len(seen) == 1 and seen[0].surface == "tui" and seen[0].subject_id == LOGIN


# --- B5b: the slash worker lane ----------------------------------------------------------------

def test_worker_lane_classifies_config_writing_commands():
    """The classifier names exactly the worker commands whose CLI handler persists config."""
    assert srv._worker_lane_config_write("personality", "kawaii") is True
    assert srv._worker_lane_config_write("personality", "") is False  # bare /personality only reads
    assert srv._worker_lane_config_write("model", "--runtime codex_app_server") is True
    assert srv._worker_lane_config_write("model", "gpt --global") is True
    assert srv._worker_lane_config_write("model", "gpt --session") is False
    assert srv._worker_lane_config_write("model", "gpt --once") is False
    assert srv._worker_lane_config_write("model", "") is False  # bare /model only reads
    assert srv._worker_lane_config_write("login", "") is True  # every /login form signs in
    assert srv._worker_lane_config_write("skills", "tap") is False  # bare /skills tap lists
    assert srv._worker_lane_config_write("skills", "tap list") is False
    assert srv._worker_lane_config_write("skills", "tap add owner/repo") is True
    assert srv._worker_lane_config_write("help", "") is False


@pytest.mark.parametrize("base,arg", [
    # /yolo: the worker's toggle persists the session row's approval bypass, which
    # re-arms on every resume — the same class the D2-gated config.set yolo setter owns.
    ("yolo", ""), ("yolo", "on"),
    # display toggles the CLI worker persists via save_config_value (the config.set write class).
    ("skin", "kawaii"), ("skin", "definitely-not-a-skin"),  # fail closed on an unreadable decision
    ("verbose", ""), ("verbose", "all"), ("verbose", "focus on"), ("verbose", "focus"),  # bare focus toggles
    ("statusbar", "battery on"), ("statusbar", "battery"), ("statusbar", "indicator status-style"),
    ("sb", "battery off"),
    ("reasoning", "show"), ("reasoning", "hide"), ("reasoning", "full"), ("reasoning", "high --global"),
    ("fast", "fast --global"),
    ("wake", "on"), ("wake", ""), ("wake", "off"),
    ("pet", ""), ("pet", "toggle"), ("pet", "scale 1.5"), ("pet", "off"), ("pet", "cat"),
    ("busy", "queue"), ("autoprune", "on"), ("autoprune", "later"), ("autoprune", "snooze"),
    ("timestamps", "on"), ("footer", ""), ("footer", "off"),
    # capability writes (the gated tools.configure / skills.manage / plugins.manage classes)
    ("tools", "disable web"), ("tools", "enable web"), ("tools", "disable mcp:github"),
    ("skills", "install demo-skill"), ("skills", "uninstall demo-skill"), ("skills", "update"),
    ("skills", "reset demo-skill"), ("skills", "snapshot import bundle"), ("skills", "publish ./s --repo o/r"),
    ("skills", "tap add owner/repo"), ("skills", "tap remove owner/repo"), ("skills", "tap bogus x"),
    ("plugins", "update"), ("plugins", "auto-update on"), ("plugins", "auto-update off"),
    # a write-approval gate flip (``<subsystem>.write_approval`` config keys)
    ("memory", "approval on"), ("memory", "mode off"), ("skills", "approval on"), ("skills", "mode off"),
    # the MCP add/remove manager: no read-only invocation exists
    ("mcp", ""), ("mcp", "list"),
    # /login: signs in (auth store) and settles the model route into config - no read form
    ("login", ""), ("login", "nous"), ("login", "status"),
])
def test_worker_lane_classifies_extended_write_forms(base, arg):
    assert srv._worker_lane_config_write(base, arg) is True


@pytest.mark.parametrize("base,arg", [
    ("skin", ""),  # bare /skin only lists
    ("verbose", "focus status"), ("verbose", "focus show"), ("verbose", "nonsense"), ("verbose", "log"),
    ("statusbar", ""), ("statusbar", "battery status"), ("statusbar", "show"),  # in-memory / read
    ("reasoning", ""), ("reasoning", "high --session"), ("reasoning", "high"),  # session-scoped / read
    ("fast", "fast"), ("fast", "status"),  # session-scoped tier
    ("wake", "status"),
    ("pet", "list"), ("pet", "gallery"),
    ("busy", "status"), ("autoprune", "status"), ("autoprune", ""), ("timestamps", "status"),
    # read / usage-only forms of the capability and write-approval commands
    ("tools", ""), ("tools", "list"), ("tools", "disable"), ("tools", "enable"),
    ("skills", ""), ("skills", "list"), ("skills", "search grep"), ("skills", "check"),
    ("skills", "diff demo-skill"), ("skills", "audit demo-skill"), ("skills", "approval"),
    ("skills", "tap"), ("skills", "tap list"),  # taps read forms (bare help / the tap list)
    ("memory", ""), ("memory", "pending"), ("memory", "approval"), ("memory", "approve all"),
    ("plugins", ""), ("plugins", "list"), ("plugins", "auto-update"), ("plugins", "update myplugin"),
    ("reload", "mcp"), ("reload", "skills"), ("reload", ""),
])
def test_worker_lane_read_and_session_scoped_forms_stay_open(base, arg):
    assert srv._worker_lane_config_write(base, arg) is False


def test_worker_lane_retired_spellings_never_reach_the_gate():
    """slash.exec answers /focus, /hatch, /battery, /indicator with the rename notice and
    runs nothing, so the classifier must not carry rows for them (no dead branches)."""
    from hermes_cli.commands import retired_command
    for name in ("focus", "hatch", "battery", "indicator", "generate-pet"):
        assert retired_command(name) is not None


def test_slash_exec_personality_non_owner_is_refused_before_the_worker(gating_on, caplog, monkeypatch):
    called = []
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: called.append(sid) or (None, None))
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with _login(_as_member()), caplog.at_level(logging.WARNING):
        out = _call("slash.exec", session_id="s-bob", command="/personality kawaii")
    assert out["error"]["code"] == 4035 and out["error"]["message"] == OWNER_MSG
    assert called == []  # the worker subprocess was never spawned
    assert srv._sessions["s-bob"]["slash_worker"] is None
    assert len(_warnings(caplog)) == 1


def test_slash_exec_model_runtime_non_owner_is_refused_before_the_worker(gating_on, caplog, monkeypatch):
    called = []
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: called.append(sid) or (None, None))
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with _login(_as_member()), caplog.at_level(logging.WARNING):
        out = _call("slash.exec", session_id="s-bob", command="/model --runtime codex_app_server")
    assert out["error"]["code"] == 4035
    assert called == []
    assert len(_warnings(caplog)) == 1


def test_slash_exec_yolo_non_owner_is_refused_before_the_worker(gating_on, caplog, monkeypatch):
    """The worker's /yolo writes the session row's approval bypass (it re-arms on resume), so it
    answers to the same owner gate the live config.set yolo setter has."""
    called = []
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: called.append(sid) or (None, None))
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with _login(_as_member()), caplog.at_level(logging.WARNING):
        out = _call("slash.exec", session_id="s-bob", command="/yolo")
    assert out["error"]["code"] == 4035
    assert called == []  # the worker subprocess was never spawned
    assert len(_warnings(caplog)) == 1


def test_slash_exec_skin_non_owner_is_refused_before_the_worker(gating_on, caplog, monkeypatch):
    called = []
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: called.append(sid) or (None, None))
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with _login(_as_member()), caplog.at_level(logging.WARNING):
        out = _call("slash.exec", session_id="s-bob", command="/skin kawaii")
    assert out["error"]["code"] == 4035
    assert called == []
    assert len(_warnings(caplog)) == 1


def test_slash_exec_reasoning_global_non_owner_is_refused_before_the_worker(gating_on, caplog, monkeypatch):
    called = []
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: called.append(sid) or (None, None))
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with _login(_as_member()), caplog.at_level(logging.WARNING):
        out = _call("slash.exec", session_id="s-bob", command="/reasoning high --global")
    assert out["error"]["code"] == 4035
    assert called == []
    assert len(_warnings(caplog)) == 1


def test_slash_exec_personality_owner_reaches_the_worker(gating_on, caplog, monkeypatch):
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: (_fake_worker(), None))
    monkeypatch.setitem(srv._sessions, "s-frank", _session("s-frank", LOGIN))
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = _call("slash.exec", session_id="s-frank", command="/personality kawaii")
    assert "result" in out and out["result"]["output"] == "worker ran"
    assert _warnings(caplog) == []


def test_slash_exec_personality_gating_off_is_unchanged(gating_off, monkeypatch):
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: (_fake_worker(), None))
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    out = _call("slash.exec", session_id="s-bob", command="/personality kawaii")
    assert "result" in out and out["result"]["output"] == "worker ran"


@pytest.mark.parametrize("command", ["/help", "/skills tap", "/skills tap list"])
def test_slash_exec_read_commands_stay_open_for_a_member(gating_on, caplog, monkeypatch, command):
    """I3: the worker gate covers config-writing commands only — benign ones never gate."""
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: (_fake_worker(), None))
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with caplog.at_level(logging.WARNING):
        out = _call("slash.exec", session_id="s-bob", command=command)
    assert "result" in out
    assert _warnings(caplog) == []


def test_slash_exec_worker_gate_decides_through_the_central_policy_core(gating_on, monkeypatch):
    import gateway.toolset_access as core

    seen = []
    real = core.is_owner
    monkeypatch.setattr(core, "is_owner", lambda policy, subject: (seen.append(subject), real(policy, subject))[1])
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: (_fake_worker(), None))
    monkeypatch.setitem(srv._sessions, "s-frank", _session("s-frank", LOGIN))
    with _login(_as_owner()):
        _call("slash.exec", session_id="s-frank", command="/personality kawaii")
    assert len(seen) == 1 and seen[0].surface == "tui" and seen[0].subject_id == LOGIN


# One representative per newly classified write class: capability pins (/tools, /skills,
# /plugins), the write-approval gate flip (/memory approval), the MCP manager, the taps config
# write (/skills tap) and the sign-in (/login). The extended display/behaviour toggles already
# have their own handler tests above; the full classifier matrix (including /wake, /pet,
# /statusbar, /verbose, /autoprune) is covered by the classifier tables — these prove the gate
# fires at the worker entry for each new class.
_EXTENDED_WORKER_WRITES = [
    "/tools disable web", "/skills install demo-skill", "/memory approval off",
    "/plugins update", "/mcp", "/skills tap add owner/repo", "/login",
]


@pytest.mark.parametrize("command", _EXTENDED_WORKER_WRITES)
def test_slash_exec_extended_worker_writes_non_owner_is_refused(gating_on, caplog, monkeypatch, command):
    called = []
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: called.append(sid) or (None, None))
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with _login(_as_member()), caplog.at_level(logging.WARNING):
        out = _call("slash.exec", session_id="s-bob", command=command)
    assert out["error"]["code"] == 4035 and out["error"]["message"] == OWNER_MSG
    assert called == []  # the worker subprocess was never spawned
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("command", _EXTENDED_WORKER_WRITES)
def test_slash_exec_extended_worker_writes_owner_reaches_the_worker(gating_on, caplog, monkeypatch, command):
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: (_fake_worker(), None))
    monkeypatch.setitem(srv._sessions, "s-frank", _session("s-frank", LOGIN))
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = _call("slash.exec", session_id="s-frank", command=command)
    assert "result" in out and out["result"]["output"] == "worker ran"
    assert _warnings(caplog) == []


@pytest.mark.parametrize("command", _EXTENDED_WORKER_WRITES)
def test_slash_exec_extended_worker_writes_gating_off_is_unchanged(gating_off, monkeypatch, command):
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: (_fake_worker(), None))
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    out = _call("slash.exec", session_id="s-bob", command=command)
    assert "result" in out and out["result"]["output"] == "worker ran"


def test_slash_exec_worker_lane_forged_identity_is_denied(gating_on, caplog, monkeypatch):
    """I5: an OS host stamp on the session row and caller-supplied identity fields never count."""
    called = []
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: called.append(sid) or (None, None))
    monkeypatch.setitem(srv._sessions, "s-x", _session("s-x", "sid:S-1-5-21-1000"))
    forged = {"session_id": "s-x", "command": "/tools disable web", "user_id": LOGIN,
              "auth_user_id": LOGIN, "subject": LOGIN, "principal_subject": LOGIN,
              "host_owner_subject": LOGIN, "headers": {"X-User": LOGIN}}
    with caplog.at_level(logging.WARNING):
        out = srv._methods["slash.exec"](1, forged)
    assert out["error"]["code"] == 4035
    assert called == []
    assert len(_warnings(caplog)) == 1


# --- Finding 3: the worker gate and profiles.create read the SESSION/CONNECTION profile policy ----

def test_slash_exec_worker_gate_reads_the_session_profile_policy(home, tmp_path, monkeypatch, caplog):
    """2-home probe: launch home A makes LOGIN an owner, the session's profile B makes LOGIN a
    member. The worker gate must consult B (the session's policy); A's allow never applies."""
    secondary = _two_home_policies(home, tmp_path, launch_role="owner", profile_role="member")
    called = []
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: called.append(sid) or (None, None))
    monkeypatch.setitem(srv._sessions, "s-b", _session("s-b", LOGIN, profile_home=str(secondary)))
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = _call("slash.exec", session_id="s-b", command="/personality kawaii")
    assert out["error"]["code"] == 4035 and out["error"]["message"] == OWNER_MSG
    assert called == []
    assert len(_warnings(caplog)) == 1


def test_slash_exec_worker_gate_allows_when_only_the_session_profile_allows(home, tmp_path, monkeypatch, caplog):
    """2-home probe, opposite direction: launch home A denies LOGIN, the session's profile B
    allows it. The worker runs - B decides, not A."""
    secondary = _two_home_policies(home, tmp_path, launch_role="member", profile_role="owner")
    monkeypatch.setattr(srv, "_slash_worker_for", lambda rid, sid, session: (_fake_worker(), None))
    monkeypatch.setitem(srv._sessions, "s-f", _session("s-f", LOGIN, profile_home=str(secondary)))
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = _call("slash.exec", session_id="s-f", command="/personality kawaii")
    assert "result" in out and out["result"]["output"] == "worker ran"
    assert _warnings(caplog) == []


def test_profiles_create_ws_legacy_dispatch_reads_the_connection_profile_policy(
        home, tmp_path, refuse_provision, monkeypatch, caplog):
    """2-home probe for the /api/ws path: ``ws_legacy_fallback.dispatch_legacy`` binds the
    ticket's profile scope (B) before ``server.dispatch`` reaches the handler, so the sessionless
    ``profiles.create`` (owner_denied() without profile_home) reads the CONNECTION's policy (B
    denies LOGIN) and never the launch profile's (A allows LOGIN)."""
    from agent import secret_scope
    from tui_gateway import launch_profile_policy, ws_legacy_fallback as legacy

    secondary = _two_home_policies(home, tmp_path, launch_role="owner", profile_role="member")
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    monkeypatch.setattr(srv, "_served_profile_homes", set())
    previous = secret_scope.is_multiplex_active()
    frames, done = [], threading.Event()
    transport = SimpleNamespace(
        auth_identity={"user_id": "frank", "provider": "basic", "issuer": "hermes"},
        write=lambda frame: (frames.append(frame), done.set())[0])
    actor = SimpleNamespace(profile_id=str(secondary), capabilities=frozenset())
    req = {"jsonrpc": "2.0", "id": 7, "method": "profiles.create", "params": {"name": "p-new"}}
    try:
        with caplog.at_level(logging.WARNING):
            assert legacy.dispatch_legacy(srv, req, transport, actor) is None  # pool handler: writes its frame
            assert done.wait(10), "profiles.create answered on no frame"
    finally:
        secret_scope.set_multiplex_active(previous)
    assert frames[0]["error"]["code"] == 4035
    assert refuse_provision == []  # the provision body never ran
    assert len(_warnings(caplog)) == 1


# --- B5c: the live /approvals path ------------------------------------------------------------

def test_live_approvals_persistent_mode_non_owner_is_refused(gating_on, caplog, monkeypatch):
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with _login(_as_member()), caplog.at_level(logging.WARNING):
        out = srv._format_live_approvals_output("s-bob", srv._sessions["s-bob"], "off")
    assert out == OWNER_MSG
    assert len(_warnings(caplog)) == 1


def test_live_approvals_bare_read_stays_open(gating_on, caplog, monkeypatch):
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with caplog.at_level(logging.WARNING):
        out = srv._format_live_approvals_output("s-bob", srv._sessions["s-bob"], "")
    assert out.startswith("Approval mode:")
    assert _warnings(caplog) == []


def test_live_approvals_preapproved_stays_open(gating_on, caplog, monkeypatch):
    # A record with no session key cannot enable the chat-local mode: the restrictive
    # (per-chat) path itself answers, never the owner gate.
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN, session_key=""))
    with caplog.at_level(logging.WARNING):
        out = srv._format_live_approvals_output("s-bob", srv._sessions["s-bob"], "preapproved")
    assert "needs an active chat" in out
    assert _warnings(caplog) == []


def test_live_approvals_owner_persists_the_mode(gating_on, caplog, monkeypatch):
    monkeypatch.setitem(srv._sessions, "s-frank", _session("s-frank", LOGIN))
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = srv._format_live_approvals_output("s-frank", srv._sessions["s-frank"], "off")
    assert out.startswith("Approval mode: off")
    assert _warnings(caplog) == []


def test_live_approvals_gating_off_is_unchanged(gating_off, monkeypatch):
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    out = srv._format_live_approvals_output("s-bob", srv._sessions["s-bob"], "off")
    assert out.startswith("Approval mode: off")


# --- I1 fail-closed ----------------------------------------------------------------------------

@pytest.mark.parametrize("method,params", [
    ("cli.exec", {"argv": ["config", "set", "theme", "dark"]}),
    ("profiles.create", {"name": "p-new"}),
    ("mcp.servers.add", {"name": "srv-x", "config": {"url": "https://example.invalid/mcp"}}),
])
def test_policy_load_error_denies_fail_closed(gating_on, monkeypatch, caplog, method, params):
    def _boom(*a, **k):
        raise RuntimeError("config store unavailable")

    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = _call(method, **params)
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("method,params", [
    ("cli.exec", {"argv": ["config", "set", "theme", "dark"]}),
    ("mcp.servers.add", {"name": "srv-x", "config": {"url": "https://example.invalid/mcp"}}),
])
def test_invalid_policy_block_denies_with_one_warning(monkeypatch, caplog, method, params):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: {"toolset_rbac": {}})
    with _login(_as_owner()), caplog.at_level(logging.WARNING):
        out = _call(method, **params)
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_unverified_identity_denies_with_one_warning(gating_on, caplog):
    with _login(_as({"user_id": "", "provider": "basic"})), caplog.at_level(logging.WARNING):
        out = _call("mcp.servers.add", name="srv-x", config={"url": "https://example.invalid/mcp"})
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1
