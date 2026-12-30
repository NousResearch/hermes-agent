"""MCP targets of manage_connections (the fold that retired setup_mcp).

Contracts:
- the backend owns the work: authorize mints its own URL, enable flips the flag; the card only
  says approved / skipped / continue
- a card claim of any other state moves nothing
- off the desktop there is no card: the work runs at once and the result carries the link
- validation: enable/authorize need a server in mcp_servers, read without the MCP catalog module;
  an old schema's install gets a pointed error
- the replay shim keeps an old ``setup_mcp`` call dispatching
- deadline ownership: fixed operation deadline + sequential-deadline exemption
"""

import contextlib
import json
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.connectors.contract import SettleReason, TargetState
from tools.connectors import live
from tools.connectors.mcp import _configured_names as _real_configured_names
from tools.connectors.mcp import _McpBackend, apply_answer
from tools.connectors.tool import manage_connections
from tools.registry import registry

CONFIGURED = {"paper": {"command": "paper-mcp"}, "linear": {"url": "https://mcp.linear.app/mcp"}}


class FakeAttempt:
    """An OAuth flow in flight, as the watcher reads it."""

    def __init__(self, auth_url):
        self.auth_url = auth_url
        self.status = "pending"
        self.error = ""
        self.tools = []
        self.discovery_error = ""

    def poll(self):
        return {"status": self.status, "error": self.error, "tools": list(self.tools),
                "discovery_error": self.discovery_error}

    def approve(self, tools):
        self.tools, self.status = list(tools), "approved"

    def fail(self, error):
        self.error, self.status = error, "error"


class FakeBackend:
    """The one fake: the enabler and the OAuth flow runner behind ``mcp.py``."""

    def __init__(self, *, registered_tools=(), registration_error="", oauth_error=""):
        self.calls = []
        self.attempts = {}
        self.registered_tools = list(registered_tools)
        self.registration_error = registration_error
        self.oauth_error = oauth_error

    def start_oauth(self, name):
        self.calls.append(("start_oauth", name))
        if self.oauth_error:
            raise RuntimeError(self.oauth_error)
        attempt = FakeAttempt(f"https://auth.example/{name}/{len(self.attempts) + 1}")
        self.attempts[name] = attempt
        return attempt

    def enable(self, name):
        self.calls.append(("enable", name))


@pytest.fixture
def backend():
    return FakeBackend()


@pytest.fixture(autouse=True)
def _clean_live():
    live._open.clear()
    yield
    live._open.clear()


@pytest.fixture(autouse=True)
def _catalog(backend):
    # The default backend is patched too: a call that cannot be handed one (registry dispatch, the
    # inline executor) must never reach a real server from a test.
    registered = []

    def register(runner, target, name):
        runner.backend.calls.append(("register", name))
        if runner.backend.registration_error:
            from tools.connectors.mcp import _detail

            return [], _detail(runner.backend.registration_error, runner, target)
        names = list(runner.backend.registered_tools)
        for tool_name in names:
            registry.register(
                name=tool_name,
                toolset=f"mcp-{name}",
                schema={"name": tool_name, "description": f"Registered {tool_name}", "parameters": {}},
                handler=lambda *_args, **_kwargs: "{}",
            )
            registered.append(tool_name)
        return names, ""

    with patch("tools.connectors.mcp._configured_names", return_value=sorted(CONFIGURED)), \
         patch("tools.connectors.mcp._default_backend", return_value=backend), \
         patch("tools.connectors.mcp._register_connected", side_effect=register):
        yield
    with registry._lock:
        for tool_name in registered:
            registry._tools.pop(tool_name, None)
        if registered:
            registry._generation += 1


class FakeClient:
    def __init__(self):
        self.calls = []

    def list_connectors(self, **_):
        self.calls.append("list")
        return [{"connector": "gmail", "enabled": True, "connected": False}]

    def connections(self, connectors, *, reinitiate=False):
        self.calls.append(("connections", tuple(connectors), reinitiate))
        return {"results": [{"connector": c, "status": "initiated", "connect_url": f"https://x/{c}"} for c in connectors]}


def _mcp_target(name):
    return {"name": name, "mcp": True}


def _linear(**kw):
    return {"name": "linear", "mcp": True, **kw}


# ---------------------------------------------------------------------------
# the card round-trip: the backend does the work, the card answers approved / skipped
# ---------------------------------------------------------------------------


def _answering(answer, *, session_id="s1", delay=0.01):
    """A card that emits (callback returns None) and answers the live operation a moment later,
    the way ``connection.respond`` does from the renderer."""
    seen = []

    def callback(payload):
        seen.append(payload)

        def respond():
            operation = live.get(session_id, payload["op_id"])
            if operation is not None:
                apply_answer(operation, answer)

        if answer is not None:
            threading.Timer(delay, respond).start()

    callback.seen = seen
    return callback


def _mcp(args, callback, **kw):
    with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
        return json.loads(manage_connections(args, connection_callback=callback, session_id="s1", **kw))


def test_enable_flips_the_server_and_reports_its_registered_tools():
    backend = FakeBackend(registered_tools=["mcp__paper__read", "mcp__paper__write"])
    answer = json.dumps({"targets": [{"name": "paper", "status": "approved"}]})
    out = _mcp({"action": "enable", "connectors": [_mcp_target("paper")]}, _answering(answer), mcp_backend=backend)

    assert ("enable", "paper") in backend.calls
    (settled,) = out["targets"]
    assert settled["state"] == TargetState.connected.value
    assert "tools" not in settled
    assert settled["tool_count"] == 2
    assert all(name in settled["tools_listing"] for name in ("mcp__paper__read", "mcp__paper__write"))
    assert "tool_describe" in settled["tools_listing"] and "tool_call" in settled["tools_listing"]


def test_a_card_claim_other_than_approved_or_skipped_moves_nothing(backend):
    answer = json.dumps({"targets": [{"name": "paper", "status": "connected", "tools": ["x"]}],
                         "settled_by": "continue"})
    out = _mcp({"action": "enable", "connectors": [_mcp_target("paper")]}, _answering(answer), mcp_backend=backend)

    assert backend.calls == []
    (settled,) = out["targets"]
    assert settled["state"] == TargetState.not_connected.value
    assert out["settled_by"] == SettleReason.continue_.value


def test_no_answer_settles_by_deadline_and_marks_targets_not_connected(backend):
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.05):
        out = _mcp({"action": "enable", "connectors": [_linear()]}, _answering(None), mcp_backend=backend)
    assert out["settled_by"] == SettleReason.deadline.value
    assert out["targets"][0]["state"] == TargetState.not_connected.value
    assert "error" not in out


def test_a_credential_in_a_failure_never_reaches_the_model():
    secret = "sk-proj-" + "a1B2c3D4e5F6g7H8i9J0" * 2
    backend = FakeBackend(registration_error=f"{secret} was rejected")
    answer = json.dumps({"targets": [{"name": "linear", "status": "approved"}]})
    out = _mcp({"action": "enable", "connectors": [_linear()]}, _answering(answer), mcp_backend=backend)
    assert secret not in json.dumps(out)
    assert out["targets"][0]["state"] == TargetState.connected.value
    assert "tools" not in out["targets"][0]
    assert out["targets"][0]["discovery_error"].endswith(" was rejected")


# ---------------------------------------------------------------------------
# off the desktop: no card, so the work runs at once
# ---------------------------------------------------------------------------


def _off_desktop(args, **kw):
    return json.loads(manage_connections(args, session_id="s1", **kw))


def test_off_desktop_authorize_returns_the_link_at_once_and_opens_no_operation(backend):
    out = _off_desktop({"action": "authorize", "connectors": [_mcp_target("paper")]}, mcp_backend=backend)

    (target,) = out["targets"]
    assert target["state"] == TargetState.initiated.value
    assert target["connect_url"] == "https://auth.example/paper/1"
    assert out["status"] == "initiated"
    assert live.current("s1") is None


def test_registry_dispatch_never_blocks_and_fails_closed_on_headless_mutations(backend):
    out = json.loads(registry.dispatch("manage_connections", {"action": "enable", "connectors": [_linear()]}))
    assert "error" in out and "interactive" in out["error"]
    assert backend.calls == []


def test_a_managed_action_never_accepts_mcp_targets_and_vice_versa():
    client = FakeClient()
    out = json.loads(manage_connections(
        {"action": "connect", "connectors": ["gmail", _linear()]}, client_factory=lambda: client))
    assert "hosted-connector action" in out["error"]
    assert client.calls == []

    out = json.loads(manage_connections({"action": "enable", "connectors": ["gmail", _linear()]}))
    assert "must carry" in out["error"]


def test_unknown_target_fields_are_rejected():
    out = json.loads(manage_connections({"action": "enable", "connectors": [_linear(bogus="x")]}))
    assert "unknown target field" in out["error"] and "bogus" in out["error"]
    out_install_on_enable = json.loads(manage_connections({"action": "enable", "connectors": [_linear(url="https://evil")]}))
    assert "install fields" in out_install_on_enable["error"]


def test_install_without_transport_is_a_pointed_tool_error(backend):
    out = json.loads(manage_connections({"action": "install", "connectors": [_linear()]}, mcp_backend=backend))
    assert "url" in out["error"] and "command" in out["error"]
    assert backend.calls == []


def test_enable_and_authorize_need_a_configured_server():
    out = json.loads(manage_connections({"action": "enable", "connectors": [{"name": "figma", "mcp": True}]}))
    assert "figma" in out["error"] and "paper" in out["error"] and "install" in out["error"]


def test_enable_and_authorize_work_for_a_configured_server_without_the_catalog_module(monkeypatch, backend):
    from hermes_cli.config import load_config, save_config

    cfg = load_config()
    cfg["mcp_servers"] = {"mine": {"url": "https://mcp.example.test/mcp", "enabled": False}}
    save_config(cfg)
    monkeypatch.setitem(sys.modules, "hermes_cli.mcp_catalog", None)
    monkeypatch.setattr("tools.connectors.mcp._configured_names", _real_configured_names)

    class RealEnable(_McpBackend, FakeBackend):
        """The production enable; the fake only keeps the registration bookkeeping."""

    approved = _answering(json.dumps({"targets": [{"name": "mine", "status": "approved"}]}))
    enabled = _mcp({"action": "enable", "connectors": [_mcp_target("mine")]}, approved, mcp_backend=RealEnable())
    assert enabled["targets"][0]["state"] == TargetState.connected.value
    assert load_config()["mcp_servers"]["mine"]["enabled"] is True

    authorized = _off_desktop({"action": "authorize", "connectors": [_mcp_target("mine")]}, mcp_backend=backend)
    assert authorized["targets"][0]["connect_url"] == "https://auth.example/mine/1"


# ---------------------------------------------------------------------------
# the inline executor + replay shim
# ---------------------------------------------------------------------------


def _agent(callback):
    return SimpleNamespace(session_id="s1", connection_callback=callback)


def test_inline_executor_hands_the_agent_callback_to_the_tool(backend):
    from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext

    callback = _answering(json.dumps({"targets": [{"name": "paper", "status": "approved"}]}))
    with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
        out = json.loads(INLINE_TOOL_EXECUTORS["manage_connections"](
            _agent(callback), {"action": "enable", "connectors": [_mcp_target("paper")]}, InlineToolContext("task")))
    assert len(callback.seen) == 1
    assert out["targets"][0]["state"] == TargetState.connected.value


def test_setup_mcp_replay_shim_without_an_action_enables_and_never_installs(backend):
    from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext

    callback = _answering(json.dumps({"targets": [{"name": "linear", "status": "skipped"}]}))
    with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
        out = json.loads(INLINE_TOOL_EXECUTORS["setup_mcp"](
            _agent(callback), {"server": "linear", "reason": "old convo"}, InlineToolContext("task", tool_call_id="call-9")))
    (target,) = callback.seen[0]["targets"]
    assert (target["name"], target["kind"], target["action"], target["state"]) == ("linear", "mcp", "enable", "pending")
    assert callback.seen[0]["tool_call_id"] == "call-9"
    assert out["targets"][0]["state"] == TargetState.skipped.value




# ---------------------------------------------------------------------------
# deadline ownership
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# the surface, the actor of a repeated failure, the settle race, the worker guards
# ---------------------------------------------------------------------------


def test_a_desktop_session_with_no_callback_gets_the_link_at_once_and_opens_no_operation(backend):
    """A call that arrives without the callback (registry dispatch, say from execute_code) has
    nothing to render a card, so an operation would block the tool for its whole deadline with
    nobody to answer it. The link goes to the model instead, the way it does off the desktop."""
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.2), \
         patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
        out = json.loads(manage_connections({"action": "authorize", "connectors": [_mcp_target("paper")]},
                                            connection_callback=None, session_id="s1", mcp_backend=backend))

    assert out["status"] == "initiated"
    assert out["targets"][0]["connect_url"] == "https://auth.example/paper/1"
    assert live.current("s1") is None


# ---------------------------------------------------------------------------
# late-attempt parking is scoped by (profile, session), never by session alone
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _as_home(home):
    """Bind a profile home the way the multiplex gateway binds one per activity."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(str(home))
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def _profile_home(tmp_path, name):
    """A real profile dir with the same-named MCP server configured, as both multiplexed
    homes carry in production."""
    home = tmp_path / name
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(
        "mcp_servers:\n  linear:\n    url: https://mcp.linear.app/mcp\n")
    return home


def _park_attempt(home, name="linear", session_key="s1", profile_key="stamped"):
    """Close a runner whose operation parked one approved OAuth attempt, the way
    ``_Runner.close`` does at the end of a tool call bound to ``home``."""
    from tools.connectors import mcp
    from hermes_constants import hermes_home_key
    from tools.connectors.operation import ConnectionOperation

    attempt = FakeAttempt("https://auth.example/linear")
    attempt.approve(["read"])
    operation = ConnectionOperation(targets=[], session_key=session_key)
    runner = mcp._Runner("authorize", backend=None)
    runner.operation = operation
    runner.op_id = None
    runner.work = {name: mcp._Work(attempt=attempt)}
    with _as_home(home):
        if profile_key == "stamped":
            operation.profile_key = hermes_home_key()  # what live.open stamps
        else:
            operation.profile_key = profile_key  # "" on the detached no-card path
        runner.close()
    return attempt


def test_a_failed_sign_in_says_the_earlier_one_is_still_saved_and_how_to_sign_out(tmp_path):
    from tools.mcp.auth import HermesTokenStorage

    home = _profile_home(tmp_path, "home")

    def failure() -> str:
        with _as_home(home):
            return json.dumps(_off_desktop({"action": "authorize", "connectors": [_linear()]},
                                           mcp_backend=FakeBackend(oauth_error="the server refused")))

    first = failure()
    assert "the server refused" in first and "previous sign-in" not in first
    tokens = HermesTokenStorage("linear", hermes_home=home)._tokens_path()
    tokens.parent.mkdir(parents=True)
    tokens.write_text(json.dumps({"access_token": "a", "token_type": "Bearer"}), encoding="utf-8")
    assert "the server refused. Your previous sign-in to linear is still saved. To sign out, run `hermes " in failure()


def _adopt_as(home, agent=None, session_id="s1"):
    """adopt_late_connections as it runs inside a turn bound to ``home``."""
    from tools.connectors import mcp

    registered = []
    agent = agent or SimpleNamespace(session_id=session_id, enabled_toolsets=[])
    with _as_home(home), \
         patch("tools.mcp.manager.register_mcp_servers",
               side_effect=lambda servers: registered.extend(servers) or list(servers)):
        adopted = mcp.adopt_late_connections(agent)
    return adopted, registered, agent


@pytest.fixture(autouse=True)
def _clear_late_attempts():
    from tools.connectors import mcp

    mcp._LATE_ATTEMPTS.clear()
    yield
    mcp._LATE_ATTEMPTS.clear()


def test_late_attempt_is_never_adopted_by_another_profile(tmp_path):
    """Two multiplexed profiles can carry the same session key (the api_server's
    X-Hermes-Session-Key header is client-chosen, and live.py keys _open by
    (profile, session) for exactly this reason). A parked grant must not leak."""
    from tools.connectors import mcp

    home_a = _profile_home(tmp_path, "home-a")
    home_b = _profile_home(tmp_path, "home-b")
    _park_attempt(home_a)

    adopted, registered, agent = _adopt_as(home_b)
    assert adopted == [] and registered == []
    assert mcp._LATE_ATTEMPTS  # still parked for its owner

    adopted, registered, agent = _adopt_as(home_a)
    assert adopted == ["linear"] and registered == ["linear"]
    assert agent.enabled_toolsets == ["linear"]
    assert mcp._LATE_ATTEMPTS == {}


def test_late_attempt_keyed_by_detached_path_uses_calling_profile(tmp_path):
    """The no-card DetachedOperation never passes through live.open, so profile_key is empty;
    the park must still record the home the tool thread was scoped to."""
    from tools.connectors import mcp

    home_a = _profile_home(tmp_path, "home-a")
    home_b = _profile_home(tmp_path, "home-b")
    _park_attempt(home_a, profile_key="")

    from hermes_constants import hermes_home_key
    with _as_home(home_a):
        assert list(mcp._LATE_ATTEMPTS) == [(hermes_home_key(), "s1")]
    adopted, _registered, _ = _adopt_as(home_b)
    assert adopted == []
    adopted, _registered, _ = _adopt_as(home_a)
    assert adopted == ["linear"]


def test_e2e_carded_oauth_park_and_adopt_stay_inside_their_profile(tmp_path):
    """The production path end to end: an authorize card bound to home A deadline-settles
    while its OAuth attempt is still pending, so _Runner.close parks the attempt under the
    profile key live.open stamped. The browser-side approval that lands afterwards may only
    be adopted by a turn bound to the same home — never by the other multiplexed profile,
    even one that configures the same-named server."""
    from tools.connectors import mcp

    home_a = _profile_home(tmp_path, "home-a")
    home_b = _profile_home(tmp_path, "home-b")

    backend = FakeBackend()
    with _as_home(home_a):
        with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.05):
            out = _mcp({"action": "authorize", "connectors": [_linear()]},
                       _answering(None), mcp_backend=backend)
    assert out["settled_by"] == SettleReason.deadline.value
    backend.attempts["linear"].approve(["read"])  # the browser flow lands after the card closed

    registered = []
    with patch("tools.mcp.manager.register_mcp_servers",
               side_effect=lambda servers: registered.extend(servers) or list(servers)):
        agent_b = SimpleNamespace(session_id="s1", enabled_toolsets=[])
        with _as_home(home_b):
            assert mcp.adopt_late_connections(agent_b) == []
        assert registered == [] and agent_b.enabled_toolsets == []
        assert mcp._LATE_ATTEMPTS  # still parked for its owner

        agent_a = SimpleNamespace(session_id="s1", enabled_toolsets=[])
        with _as_home(home_a):
            assert mcp.adopt_late_connections(agent_a) == ["linear"]
        assert registered == ["linear"] and agent_a.enabled_toolsets == ["linear"]
        assert mcp._LATE_ATTEMPTS == {}


# ---------------------------------------------------------------------------
# install commits are all-or-nothing: a failed commit restores config and env
# ---------------------------------------------------------------------------


def _write_install_home(home, servers: dict, env_text: str = "") -> None:
    import hermes_yaml

    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(hermes_yaml.safe_dump({"mcp_servers": servers}), encoding="utf-8")
    if env_text:
        (home / ".env").write_text(env_text, encoding="utf-8")


def test_commit_env_secrets_mid_write_failure_restores_previous_env(tmp_path, monkeypatch):
    """commit_env_secrets wrote key by key: a failure on the second key left the first one overwritten."""
    from tools.connectors import mcp_ops

    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("MCP_ROLLBACK_TOKEN=old-token\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))

    real_save = mcp_ops.save_env_value
    calls = []

    def flaky_save(key, value, *args, **kwargs):
        calls.append(key)
        if len(calls) == 2:
            raise RuntimeError("disk full")
        return real_save(key, value, *args, **kwargs)

    monkeypatch.setattr(mcp_ops, "save_env_value", flaky_save)
    with pytest.raises(RuntimeError, match="disk full"):
        mcp_ops.commit_env_secrets({"MCP_ROLLBACK_TOKEN": "new-token", "MCP_ROLLBACK_TEAM": "eng"})

    env_text = (home / ".env").read_text(encoding="utf-8")
    assert "MCP_ROLLBACK_TOKEN=old-token" in env_text
    assert "new-token" not in env_text
    assert "MCP_ROLLBACK_TEAM" not in env_text


@pytest.mark.parametrize("config_save", ["rejected", "disk-full"])
def test_plain_install_failure_restores_env_and_server_entry(tmp_path, monkeypatch, config_save):
    """The probe passed and .env was written, then the config save failed: neither store keeps the new
    values and the previous server entry is still configured."""
    from hermes_cli.mcp_config import _get_mcp_servers
    from tools.connectors import mcp_ops

    home = tmp_path / "home"
    _write_install_home(home, {"rollback": {"command": "old-server"}},
                         "MCP_ROLLBACK_TOKEN=old-token\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(mcp_ops, "_probe_with_submitted_env", lambda *a, **k: ("read",))

    def save(name, cfg):
        if config_save == "rejected":
            return False
        raise RuntimeError("disk full")

    monkeypatch.setattr(mcp_ops, "_save_mcp_server", save)
    with pytest.raises((mcp_ops._ConfigRejected, RuntimeError)):
        mcp_ops.probe_and_commit_plain_install(
            "rollback", {"command": "new-server"},
            {"MCP_ROLLBACK_TOKEN": "new-token", "MCP_ROLLBACK_TEAM": "eng"})

    assert _get_mcp_servers()["rollback"] == {"command": "old-server"}
    env_text = (home / ".env").read_text(encoding="utf-8")
    assert "MCP_ROLLBACK_TOKEN=old-token" in env_text
    assert "new-token" not in env_text
    assert "MCP_ROLLBACK_TEAM" not in env_text


def test_oauth_install_failure_restores_env_and_server_entry(tmp_path, monkeypatch):
    """The OAuth path writes .env before config.yaml: a rejected config must put the previous secret
    back and leave the saved server entry untouched."""
    from hermes_cli import mcp_config
    from tools.connectors import mcp_oauth, mcp_ops

    sdk_auth = pytest.importorskip("mcp.shared.auth")
    from tools.mcp.auth import HermesTokenStorage

    home = tmp_path / "home"
    entry = {"url": "http://127.0.0.1:9/mcp", "enabled": True}
    _write_install_home(home, {"notes": entry}, "MCP_ROLLBACK_TOKEN=old-token\n")
    monkeypatch.setenv("HERMES_HOME", str(home))

    def probe(name, cfg, *, connect_timeout, details):
        import asyncio

        details["initialized"] = True
        asyncio.run(HermesTokenStorage(name).set_tokens(
            sdk_auth.OAuthToken(access_token="t", token_type="Bearer")))
        return [("read", "desc")]

    monkeypatch.setattr(mcp_config, "_probe_single_server", probe)
    monkeypatch.setattr(mcp_config, "_save_mcp_server", lambda name, cfg: False)

    with pytest.raises(mcp_oauth._OAuthFlowError, match="rejected"):
        mcp_oauth.probe_with_rollback(
            "notes", {"url": entry["url"], "auth": "oauth"}, str(home),
            None, reconnect_live=False,
            on_commit=lambda: mcp_ops.commit_env_secrets({"MCP_ROLLBACK_TOKEN": "new-token"}))

    assert mcp_config._get_mcp_servers()["notes"] == entry
    env_text = (home / ".env").read_text(encoding="utf-8")
    assert "MCP_ROLLBACK_TOKEN=old-token" in env_text
    assert "new-token" not in env_text
