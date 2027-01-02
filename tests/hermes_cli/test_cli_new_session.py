"""Regression tests for CLI fresh-session commands."""

from __future__ import annotations

import importlib
import os
import sys
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli import model_switch as _model_switch_mod
from tests.fixtures.gateway_owner import GatewayOwner
from tests.fixtures.storage_seed import seed_messages
from tools.todo_tool import TodoStore


class _FakeCompressor:
    """Minimal stand-in for ContextCompressor."""

    def __init__(self):
        self.last_prompt_tokens = 500
        self.last_completion_tokens = 200
        self.last_total_tokens = 700
        self.compression_count = 3
        self._context_probed = True


class _FakeAgent:
    def __init__(self, session_id: str, session_start):
        self.session_id = session_id
        self.session_start = session_start
        self.model = "anthropic/claude-opus-4.6"
        self._last_flushed_db_idx = 7
        self._todo_store = TodoStore()
        self._todo_store.write(
            [{"id": "t1", "content": "unfinished task", "status": "in_progress"}]
        )
        self.commit_memory_session = MagicMock()
        self._invalidate_system_prompt = MagicMock()

        # Token counters (non-zero to verify reset)
        self.session_total_tokens = 1000
        self.session_input_tokens = 600
        self.session_output_tokens = 400
        self.session_prompt_tokens = 550
        self.session_completion_tokens = 350
        self.session_cache_read_tokens = 100
        self.session_cache_write_tokens = 50
        self.session_reasoning_tokens = 80
        self.session_api_calls = 5
        self.session_estimated_cost_usd = 0.42
        self.session_cost_status = "estimated"
        self.session_cost_source = "openrouter"
        self.context_compressor = _FakeCompressor()

    def reset_session_state(self):
        """Mirror the real AIAgent.reset_session_state()."""
        self.session_total_tokens = 0
        self.session_input_tokens = 0
        self.session_output_tokens = 0
        self.session_prompt_tokens = 0
        self.session_completion_tokens = 0
        self.session_cache_read_tokens = 0
        self.session_cache_write_tokens = 0
        self.session_reasoning_tokens = 0
        self.session_api_calls = 0
        self.session_estimated_cost_usd = 0.0
        self.session_cost_status = "unknown"
        self.session_cost_source = "none"
        if hasattr(self, "context_compressor") and self.context_compressor:
            self.context_compressor.last_prompt_tokens = 0
            self.context_compressor.last_completion_tokens = 0
            self.context_compressor.last_total_tokens = 0
            self.context_compressor.compression_count = 0
            self.context_compressor._context_probed = False


def _make_cli(env_overrides=None, config_overrides=None, **kwargs):
    """Create a HermesCLI instance with minimal mocking."""
    _clean_config = {
        "model": {
            "default": "anthropic/claude-opus-4.6",
            "base_url": "https://openrouter.ai/api/v1",
            "provider": "auto",
        },
        "display": {"compact": False, "tool_progress": "all"},
        "agent": {},
        "terminal": {"env_type": "local"},
    }
    if config_overrides:
        _clean_config.update(config_overrides)
    clean_env = {"LLM_MODEL": "", "HERMES_MAX_ITERATIONS": ""}
    if env_overrides:
        clean_env.update(env_overrides)
    with patch.dict("os.environ", clean_env, clear=False):
        import cli as _cli_mod

        with patch.object(_cli_mod, "get_tool_definitions", return_value=[]), patch.dict(
            _cli_mod.__dict__, {"CLI_CONFIG": _clean_config}
        ):
            return _cli_mod.HermesCLI(**kwargs)


@pytest.fixture
def owner(tmp_path, monkeypatch):
    owner = GatewayOwner(tmp_path, monkeypatch)
    yield owner
    owner.close()


def _prepare_cli_with_active_session(owner):
    """A CLI on its gateway store, attached to the session the owner created for it at startup."""
    cli = _make_cli()
    cli._session_db = owner.client()
    # The startup session.create, without ``_ensure_gateway_session``'s process-wide tool hook: this
    # owner shares the process, and its own create would call back through it.
    cli.session_id = cli._session_db.open_session(cli)
    cli._gateway_session_open = True

    cli.agent = _FakeAgent(cli.session_id, cli.session_start)
    cli.conversation_history = [{"role": "user", "content": "hello"}]

    old_session_start = cli.session_start - timedelta(seconds=1)
    cli.session_start = old_session_start
    cli.agent.session_start = old_session_start

    # Bypass the destructive-slash confirmation gate — these tests focus on
    # the new-session mechanics, not the confirm prompt itself (covered in
    # tests/hermes_cli/test_destructive_slash_confirm.py).
    cli._confirm_destructive_slash = lambda *_a, **_kw: "once"
    return cli


@pytest.fixture(autouse=True)
def _reset_session_id_context():
    from gateway.session_context import _UNSET, _VAR_MAP

    yield
    os.environ.pop("HERMES_SESSION_ID", None)
    _VAR_MAP["HERMES_SESSION_ID"].set(_UNSET)


def test_new_command_creates_real_fresh_session_and_resets_agent_state(owner):
    cli = _prepare_cli_with_active_session(owner)
    old_session_id = cli.session_id
    old_session_start = cli.session_start

    cli.process_command("/new")

    assert cli.session_id != old_session_id

    old_session = cli._session_db.get_session(old_session_id)
    assert old_session is not None
    assert old_session["end_reason"] == "new_session"

    new_session = cli._session_db.get_session(cli.session_id)
    assert new_session is not None

    seed_messages(owner.persistence, cli.session_id, {"role": "user", "content": "next turn"})

    assert cli.agent.session_id == cli.session_id
    assert cli.agent._last_flushed_db_idx == 0
    assert cli.agent._todo_store.read() == []
    assert cli.session_start > old_session_start
    assert cli.agent.session_start == cli.session_start
    cli.agent._invalidate_system_prompt.assert_called_once()






def test_new_session_delivers_context_engine_boundary_synchronously(owner):
    """The context-engine on_session_end must fire during /new itself.

    It is cheap local state work and ordering-sensitive: it must land before
    reset_session_state() rebinds the engine to the new session. The LLM-bound
    provider extraction is what gets deferred, not this."""
    cli = _prepare_cli_with_active_session(owner)
    old_session_id = cli.session_id

    engine_calls = []
    cli.agent.context_compressor.on_session_end = (
        lambda sid, msgs: engine_calls.append((sid, list(msgs)))
    )

    cli.process_command("/new")

    assert engine_calls == [(old_session_id, [{"role": "user", "content": "hello"}])]


def test_run_cleanup_flushes_pending_memory_manager_work(tmp_path):
    """A '/new then quit' must not drop the queued old-session extraction.

    _run_cleanup gives the manager's serialized worker a bounded drain via
    flush_pending() before shutdown_all()'s short-fuse drain runs."""
    import cli as _cli_mod

    agent = MagicMock()
    mm = MagicMock()
    mm.flush_pending.return_value = True
    agent._memory_manager = mm
    agent._session_messages = []

    old_ref = _cli_mod._active_agent_ref
    _cli_mod._active_agent_ref = agent
    _cli_mod._cleanup_done = False
    try:
        _cli_mod._run_cleanup(notify_session_finalize=False)
    finally:
        _cli_mod._cleanup_done = True
        _cli_mod._active_agent_ref = old_ref

    mm.flush_pending.assert_called_once_with(timeout=10)






def test_clear_command_starts_new_session_before_redrawing(owner):
    cli = _prepare_cli_with_active_session(owner)
    cli.console = MagicMock()
    cli.show_banner = MagicMock()

    old_session_id = cli.session_id
    cli.process_command("/clear")

    assert cli.session_id != old_session_id
    assert cli._session_db.get_session(old_session_id)["end_reason"] == "new_session"
    assert cli._session_db.get_session(cli.session_id) is not None
    cli.console.clear.assert_called_once()
    cli.show_banner.assert_called_once()
    assert cli.conversation_history == []




def test_new_session_resets_token_counters(owner):
    """Regression test for #2099: /new must zero all token counters.

    Drives the real ``AIAgent.reset_session_state`` (and the real context-engine
    ``on_session_reset``) on the fake agent's attribute bag, so this guards both the
    CLI wiring (/new must call the reset) and the reset itself.
    """
    import types

    from agent.context_engine import ContextEngine
    from run_agent import AIAgent

    cli = _prepare_cli_with_active_session(owner)
    agent = cli.agent
    agent.reset_session_state = types.MethodType(AIAgent.reset_session_state, agent)
    agent._transition_context_engine_session = types.MethodType(
        AIAgent._transition_context_engine_session, agent
    )
    comp = agent.context_compressor
    comp.on_session_reset = types.MethodType(ContextEngine.on_session_reset, comp)

    assert agent.session_total_tokens > 0
    assert agent.session_api_calls > 0
    assert comp.compression_count > 0

    cli.process_command("/new")

    assert agent.session_total_tokens == 0
    assert agent.session_input_tokens == 0
    assert agent.session_output_tokens == 0
    assert agent.session_prompt_tokens == 0
    assert agent.session_completion_tokens == 0
    assert agent.session_cache_read_tokens == 0
    assert agent.session_cache_write_tokens == 0
    assert agent.session_reasoning_tokens == 0
    assert agent.session_api_calls == 0
    assert agent.session_estimated_cost_usd == 0.0
    assert agent.session_cost_status == "unknown"
    assert agent.session_cost_source == "none"

    assert comp.last_prompt_tokens == 0
    assert comp.last_completion_tokens == 0
    assert comp.last_total_tokens == 0
    assert comp.compression_count == 0


def test_new_session_with_title(capsys):
    """new_session(title=...) creates a session and sets the title."""
    cli = _make_cli()
    cli._session_db = MagicMock()
    cli.agent = _FakeAgent("old_session_id", datetime.now())
    cli.conversation_history = []

    cli.new_session(title="My Test Session")

    # Assert set_session_title was called with the new session ID and sanitized title
    cli._session_db.set_session_title.assert_called_once()
    call_args = cli._session_db.set_session_title.call_args
    assert call_args[0][0] == cli.session_id
    assert call_args[0][1] == "My Test Session"

    captured = capsys.readouterr()
    assert "My Test Session" in captured.out


# --- Startup --model/--provider survive session boundaries (#74329) ---

def _startup_reset_stub(
    *, startup_model=None, startup_provider=None,
    current_model="session-picked-model", current_provider="session-provider",
    with_startup_attrs=True,
):
    """Minimal stand-in for driving the /new model reset unbound.

    ``current_*`` is the session-scoped route (e.g. after ``/model --session``);
    ``startup_*`` is the launch-time selection ``HermesCLI.__init__`` captured.
    """
    from types import SimpleNamespace

    stub = SimpleNamespace(
        model=current_model, provider=current_provider,
        requested_provider=current_provider, base_url="", api_key="",
        _explicit_api_key=None, _explicit_base_url=None,
        api_mode="chat_completions", agent=None,
    )
    if with_startup_attrs:
        stub._startup_model = startup_model
        stub._startup_provider = startup_provider
    return stub


def _patch_model_config_default(monkeypatch, model="config-default-model", provider="config-provider"):
    import cli as _cli_mod

    monkeypatch.setitem(
        _cli_mod.CLI_CONFIG, "model", {"default": model, "provider": provider})


def _patch_switch_model(monkeypatch, calls):
    # Patch the module object imported at file top: it is fully initialized on
    # the main thread at collection, so a mid-test import here can never
    # observe a half-executed module left by another test's worker threads.

    def _fake_switch(**kwargs):
        calls.append(kwargs)
        return _model_switch_mod.ModelSwitchResult(
            success=True, new_model=kwargs["raw_input"],
            target_provider=kwargs.get("explicit_provider") or "resolved-provider",
            api_key="sk-new", base_url="https://new/v1",
            api_mode="chat_completions")

    monkeypatch.setattr(_model_switch_mod, "switch_model", _fake_switch)


@pytest.mark.parametrize(
    "startup_model,startup_provider,want_model,want_provider",
    [
        ("startup-model", None, "startup-model", "config-provider"),
        ("config-default-model", "other-provider",
         "config-default-model", "other-provider"),
        ("startup-model", "other-provider", "startup-model", "other-provider"),
    ],
)
def test_new_session_boundary_restores_startup_selection(
        monkeypatch, startup_model, startup_provider, want_model, want_provider):
    """Regression for #74329: launch flags are the baseline /new resets TO.

    Without the fix the reset re-derives from config.yaml only, so a process
    started with ``--model``/``--provider`` answers post-boundary turns with
    ``model.default`` instead of its startup route.
    """
    from hermes_cli.cli_session_mixin import _reset_model_to_session_baseline

    _patch_model_config_default(monkeypatch)
    calls = []
    _patch_switch_model(monkeypatch, calls)
    cli = _startup_reset_stub(
        startup_model=startup_model, startup_provider=startup_provider)

    _reset_model_to_session_baseline(cli, True)

    assert calls, "expected the boundary reset to go through switch_model"
    assert calls[0]["raw_input"] == want_model
    assert (calls[0]["explicit_provider"] or "") == want_provider
    assert cli.model == want_model
    assert cli.provider == want_provider


def test_new_session_boundary_without_startup_flags_uses_config_default(monkeypatch):
    """No launch flags: the boundary keeps re-deriving from config.yaml."""
    from hermes_cli.cli_session_mixin import _reset_model_to_session_baseline

    _patch_model_config_default(monkeypatch)
    calls = []
    _patch_switch_model(monkeypatch, calls)
    cli = _startup_reset_stub(with_startup_attrs=False)

    _reset_model_to_session_baseline(cli, True)

    assert calls[0]["raw_input"] == "config-default-model"
    assert cli.model == "config-default-model"


def test_new_session_boundary_switches_on_provider_only_difference(monkeypatch):
    """Same model, different provider: the whole route is compared, so a
    provider-only drift (e.g. a session-scoped ``/model --provider`` on the
    startup model) still switches back."""
    from hermes_cli.cli_session_mixin import _reset_model_to_session_baseline

    _patch_model_config_default(monkeypatch)
    calls = []
    _patch_switch_model(monkeypatch, calls)
    cli = _startup_reset_stub(
        startup_model="same-model", startup_provider="other-provider",
        current_model="same-model", current_provider="session-provider")

    _reset_model_to_session_baseline(cli, True)

    assert calls, "expected the boundary reset to go through switch_model"
    assert calls[0]["raw_input"] == "same-model"
    assert (calls[0]["explicit_provider"] or "") == "other-provider"
    assert (cli.model, cli.provider) == ("same-model", "other-provider")


def test_boundary_reset_message_names_startup_vs_config_default(monkeypatch):
    """The non-silent notice distinguishes a startup-selection restore from a
    config-default reset."""
    import cli as cli_mod
    from hermes_cli.cli_session_mixin import _reset_model_to_session_baseline

    notes = []
    monkeypatch.setattr(cli_mod, "_cprint", lambda s: notes.append(s))
    _patch_model_config_default(monkeypatch)
    _patch_switch_model(monkeypatch, [])
    cli = _startup_reset_stub(
        startup_model="startup-model", startup_provider="other-provider")
    _reset_model_to_session_baseline(cli, False)
    assert any("startup selection" in n for n in notes)

    notes.clear()
    _patch_switch_model(monkeypatch, [])
    plain = _startup_reset_stub(with_startup_attrs=False)
    _reset_model_to_session_baseline(plain, False)
    assert any("config default" in n for n in notes)

    notes.clear()
    provider_only = _startup_reset_stub(startup_provider="other-provider")
    _reset_model_to_session_baseline(provider_only, False)
    assert any("config default" in n for n in notes)
    assert not any("startup selection" in n for n in notes)


def test_wake_path_new_session_silent_restores_startup_selection(monkeypatch):
    """The wake-word path (``new_session(silent=True)``) resets like ``/new``."""
    from hermes_cli.cli_session_mixin import CLISessionMixin

    _patch_model_config_default(monkeypatch)
    monkeypatch.setitem(__import__("cli").CLI_CONFIG, "agent", {})
    calls = []
    _patch_switch_model(monkeypatch, calls)
    cli = _startup_reset_stub(
        startup_model="startup-model", startup_provider="other-provider")
    cli.session_id = "old-session"
    cli.session_start = datetime.now()
    cli.conversation_history = []
    cli.agent = None
    cli._session_db = None
    cli._pending_title = None
    cli._resumed = False
    cli._explicit_model_override = False
    cli._pending_one_turn_model_restore = None
    cli.reasoning_config = None
    cli.service_tier = None

    CLISessionMixin.new_session(cli, silent=True)

    assert calls, "expected the silent boundary reset to go through switch_model"
    assert calls[0]["raw_input"] == "startup-model"
    assert (calls[0]["explicit_provider"] or "") == "other-provider"
    assert cli.model == "startup-model"
    assert cli.provider == "other-provider"


# --- Real-constructor integration: flags → capture → /new boundary (#74329) ---

_OPENROUTER_URL = "https://openrouter.ai/api/v1"

_BASE_DISPLAY = {"compact": False, "tool_progress": "all"}


@pytest.fixture
def _offline_route(monkeypatch):
    """Neutralize every network seam in the real switch_model pipeline.

    Validation accepts, the runtime resolver echoes explicit endpoints (the
    credential under test is re-resolved, never fetched), catalogs are empty
    and capability probes return nothing. Routing, endpoint selection and
    credential scoping still run for real.
    """
    monkeypatch.setattr(
        "hermes_cli.models_validate.validate_requested_model",
        lambda *a, **k: {"accepted": True, "persist": False,
                         "recognized": True, "message": ""})

    def _fake_runtime(**kw):
        import os

        requested = str(kw.get("requested") or "")
        if kw.get("explicit_base_url"):
            base_url = kw["explicit_base_url"]
        elif requested in ("openrouter", "auto"):
            base_url = _OPENROUTER_URL
        else:
            base_url = "https://runtime-test.example/v1"
        # Production resolves provider keys from env/pool, never from the
        # session being left; the stub reads the same env source.
        api_key = kw.get("explicit_api_key")
        if not api_key and requested in ("openrouter", "auto"):
            api_key = os.environ.get("OPENROUTER_API_KEY") or "sk-test"
        return {"api_key": api_key or "sk-test",
                "base_url": base_url, "api_mode": "chat_completions"}

    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider", _fake_runtime)
    monkeypatch.setattr(
        "hermes_cli.model_switch.list_provider_models", lambda *a, **k: [])
    monkeypatch.setattr(
        "hermes_cli.model_switch.get_model_capabilities", lambda *a, **k: None)
    monkeypatch.setattr(
        "hermes_cli.model_switch.get_model_info", lambda *a, **k: None)
    monkeypatch.setattr(
        "agent.compaction.modes.native.resolve_native_compaction_capabilities",
        lambda **k: {})


def _make_startup_cli(monkeypatch, *, config_yaml, model_cfg,
                      extra_cli_cfg=None, **flags):
    """Real ``HermesCLI`` against a temp home (conftest-isolated HERMES_HOME).

    ``config_yaml`` is the on-disk file (alias/custom-provider readers use
    ``load_config``); ``model_cfg`` (+ extras) is the in-memory CLI_CONFIG the
    constructor and the boundary reset read. Both must agree.
    """
    import os
    from pathlib import Path

    import cli as cli_mod

    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(config_yaml)
    clean = {
        "model": dict(model_cfg),
        "display": dict(_BASE_DISPLAY),
        "agent": {},
        "terminal": {"env_type": "local"},
    }
    if extra_cli_cfg:
        clean.update(extra_cli_cfg)
    monkeypatch.setitem(cli_mod.__dict__, "CLI_CONFIG", clean)
    with patch.dict("os.environ", {"LLM_MODEL": "", "HERMES_MAX_ITERATIONS": ""},
                    clear=False):
        return cli_mod.HermesCLI(**flags)


class _RecordingAgent:
    """Minimal agent double: records switch_model routes for the boundary."""

    def __init__(self):
        self.switch_calls = []
        self.session_id = "old-agent-session"
        self.session_start = None
        self.reasoning_config = None

    def switch_model(self, **kwargs):
        self.switch_calls.append(kwargs)

    def reset_session_state(self):
        return None


def _boundary_round_trip(cli):
    """Simulate a ``/model --session`` switch, run the wake path, return startup."""
    startup = (cli.model, cli.provider, cli.base_url)
    cli.model = "session-model"
    cli.provider = "session-provider"
    cli.requested_provider = "session-provider"
    cli.base_url = "https://session.example/v1"
    cli.api_key = "sk-session"
    cli._explicit_api_key = "sk-session"
    cli._explicit_base_url = "https://session.example/v1"
    cli._pending_one_turn_model_restore = {"sentinel": True}
    cli.agent = _RecordingAgent()
    cli.new_session(silent=True)
    assert cli._pending_one_turn_model_restore is None
    assert cli._explicit_model_override is False
    return startup


def test_startup_model_only_survives_boundary(_offline_route, monkeypatch):
    yaml_text = (
        "model:\n  default: config-default-model\n  provider: openrouter\n"
        f"  base_url: {_OPENROUTER_URL}\n")
    cli = _make_startup_cli(
        monkeypatch, config_yaml=yaml_text,
        model_cfg={"default": "config-default-model", "provider": "openrouter",
                   "base_url": _OPENROUTER_URL},
        model="startup-model-x")
    assert (cli.model, cli.provider) == ("startup-model-x", "openrouter")

    assert _boundary_round_trip(cli) == (
        "startup-model-x", "openrouter", _OPENROUTER_URL)
    assert (cli.model, cli.provider, cli.base_url) == (
        "startup-model-x", "openrouter", _OPENROUTER_URL)
    assert cli.requested_provider == "openrouter"


def test_startup_provider_only_custom_survives_boundary(_offline_route, monkeypatch):
    relay_url = "http://127.0.0.1:8765/v1"
    yaml_text = (
        "model:\n  default: config-default-model\n  provider: openrouter\n"
        f"  base_url: {_OPENROUTER_URL}\n"
        "providers:\n  relay:\n"
        f"    base_url: {relay_url}\n    api_key: test-relay-key\n"
        "    api_mode: chat_completions\n    default_model: relay-default-model\n"
        "    models: [relay-default-model]\n")
    cli = _make_startup_cli(
        monkeypatch, config_yaml=yaml_text,
        model_cfg={"default": "config-default-model", "provider": "openrouter",
                   "base_url": _OPENROUTER_URL},
        extra_cli_cfg={"providers": {
            "relay": {"base_url": relay_url, "api_key": "test-relay-key",
                      "api_mode": "chat_completions",
                      "default_model": "relay-default-model",
                      "models": ["relay-default-model"]}}},
        provider="relay")
    # The configured custom provider's default model is picked at startup.
    assert cli.model == "relay-default-model"
    assert cli.requested_provider == "relay"
    assert cli._startup_base_url is None  # inherited global URL is not this provider's endpoint

    startup = _boundary_round_trip(cli)
    assert startup[0] == "relay-default-model"
    assert (cli.model, cli.provider, cli.base_url) == (
        "relay-default-model", startup[1], relay_url)


def test_startup_model_and_provider_survive_boundary(_offline_route, monkeypatch):
    yaml_text = (
        "model:\n  default: config-default-model\n  provider: openrouter\n"
        f"  base_url: {_OPENROUTER_URL}\n")
    cli = _make_startup_cli(
        monkeypatch, config_yaml=yaml_text,
        model_cfg={"default": "config-default-model", "provider": "openrouter",
                   "base_url": _OPENROUTER_URL},
        model="startup-model-x", provider="openrouter")

    assert _boundary_round_trip(cli) == (
        "startup-model-x", "openrouter", _OPENROUTER_URL)
    assert (cli.model, cli.provider, cli.base_url) == (
        "startup-model-x", "openrouter", _OPENROUTER_URL)
    assert cli.requested_provider == "openrouter"
    agent_route = cli.agent.switch_calls[-1]
    assert (agent_route["new_model"], agent_route["new_provider"],
            agent_route["base_url"]) == (
        "startup-model-x", "openrouter", _OPENROUTER_URL)


@pytest.mark.parametrize("credential_result", ["ok", "empty", "error"])
def test_plain_startup_restores_endpoint_after_session_alias(
        _offline_route, monkeypatch, credential_result):
    """C1: a real /model alias changes only the endpoint of a non-alias launch."""
    from hermes_cli import runtime_provider

    startup_url = "https://startup.example/v1"
    session_url = "https://session.example/v1"
    cli = _make_startup_cli(
        monkeypatch,
        config_yaml=(
            "model:\n  default: config-default-model\n  provider: openrouter\n"
            f"  base_url: {_OPENROUTER_URL}\n"
            "model_aliases:\n  sessionrelay:\n    model: startup-model-x\n"
            f"    provider: openrouter\n    base_url: {session_url}\n"
            "    api_key: session-key\n"),
        model_cfg={"default": "config-default-model", "provider": "openrouter",
                   "base_url": _OPENROUTER_URL},
        model="startup-model-x", provider="openrouter", base_url=startup_url)
    assert cli._startup_model_input is None
    assert (cli.model, cli.provider, cli.base_url) == (
        "startup-model-x", "openrouter", startup_url)

    cli._handle_model_switch("/model sessionrelay --session")
    assert (cli.model, cli.provider, cli.base_url, cli.api_key) == (
        "startup-model-x", "openrouter", session_url, "session-key")

    resolved = []
    original_resolver = runtime_provider.resolve_runtime_provider

    def resolve(**kwargs):
        if kwargs.get("explicit_base_url") == startup_url:
            resolved.append(kwargs)
            if credential_result == "error":
                raise RuntimeError("credential unavailable")
            return {"api_key": "startup-key" if credential_result == "ok" else "",
                    "base_url": startup_url, "api_mode": "chat_completions"}
        return original_resolver(**kwargs)

    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", resolve)
    cli.agent = _RecordingAgent()
    cli.new_session(silent=True)

    assert resolved, "the startup endpoint needs freshly resolved credentials"
    assert resolved == [{"requested": "openrouter", "target_model": "startup-model-x",
                         "explicit_base_url": startup_url}]
    assert (cli.model, cli.provider) == ("startup-model-x", "openrouter")
    if credential_result == "ok":
        assert (cli.base_url, cli.api_key) == (startup_url, "startup-key")
    else:
        # Fail closed to switch_model's internally consistent route, never
        # attach the session/provider credential to the startup endpoint.
        assert cli.base_url != startup_url
    assert cli._explicit_base_url == cli.base_url
    assert cli._explicit_api_key == cli.api_key
    assert cli.agent.switch_calls[-1]["base_url"] == cli.base_url
    assert cli.agent.switch_calls[-1]["api_key"] == cli.api_key


@pytest.mark.parametrize("alias_startup", [True, False])
def test_new_session_restores_credential_only_switch(
        _offline_route, monkeypatch, alias_startup):
    """Real /model --session may change just the key, not the route triple."""
    provider = "custom" if alias_startup else "openrouter"
    url = "https://relay.example/v1" if alias_startup else _OPENROUTER_URL
    monkeypatch.setenv("OPENROUTER_API_KEY", "startup-key")
    aliases = "model_aliases:\n" + "".join(
        f"  {name}:\n    model: startup-model-x\n    provider: {provider}\n"
        f"    base_url: {url}\n    api_key: {key}\n"
        for name, key in (
            (("startuprelay", "startup-key"), ("sessionrelay", "session-key"))
            if alias_startup else (("sessionrelay", "session-key"),)))
    cli = _make_startup_cli(
        monkeypatch,
        config_yaml=("model:\n  default: config-default-model\n  provider: openrouter\n"
                     f"  base_url: {_OPENROUTER_URL}\n" + aliases),
        model_cfg={"default": "config-default-model", "provider": "openrouter",
                   "base_url": _OPENROUTER_URL},
        model="startuprelay" if alias_startup else "startup-model-x",
        **({} if alias_startup else {"provider": provider}))
    startup = ("startup-model-x", provider, url, "startup-key")
    # The constructor seeds no env key for a custom host: the alias key is the explicit one.
    startup_key = cli._explicit_api_key if alias_startup else cli.api_key
    assert (cli.model, cli.provider, cli.base_url, startup_key) == startup
    cli._handle_model_switch("/model sessionrelay --session")
    assert (cli.model, cli.provider, cli.base_url, cli.api_key) == (
        *startup[:3], "session-key")
    cli.agent = _RecordingAgent()
    cli.new_session(silent=True)
    assert (cli.model, cli.provider, cli.base_url, cli.api_key) == startup
    assert cli._explicit_api_key == "startup-key"
    assert cli.agent.switch_calls[-1]["api_key"] == "startup-key"
    with patch("cli._cprint") as notice:
        cli.new_session()
    assert not any("model reset" in str(call) for call in notice.call_args_list)
    assert len(cli.agent.switch_calls) == 1


def test_new_session_keeps_unchanged_callable_credential(monkeypatch):
    """Bearer-token callbacks survive runtime resolution and /new unchanged."""
    token_provider = lambda: "test-token"
    cli = _make_cli(model="startup-model-x", provider="openrouter",
                    api_key=token_provider)
    route = (cli.model, cli.provider, cli.base_url)
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **kw: {"api_key": token_provider, "base_url": cli.base_url,
                      "provider": cli.provider, "api_mode": cli.api_mode})
    assert cli._ensure_runtime_credentials()
    assert cli.api_key is token_provider
    old_session_id = cli.session_id
    with patch.object(_model_switch_mod, "switch_model") as switch:
        cli.new_session()
    switch.assert_not_called()
    assert cli.session_id != old_session_id
    assert (cli.model, cli.provider, cli.base_url) == route
    assert cli.api_key is token_provider


def test_startup_direct_alias_endpoint_survives_boundary(_offline_route, monkeypatch):
    alias_url = "http://127.0.0.1:9999/v1"
    yaml_text = (
        "model:\n  default: config-default-model\n  provider: openrouter\n"
        f"  base_url: {_OPENROUTER_URL}\n"
        "model_aliases:\n  localrelay:\n    model: relay-alias-model\n"
        f"    provider: custom\n    base_url: {alias_url}\n")
    cli = _make_startup_cli(
        monkeypatch, config_yaml=yaml_text,
        model_cfg={"default": "config-default-model", "provider": "openrouter",
                   "base_url": _OPENROUTER_URL},
        model="localrelay")
    assert getattr(cli, "_startup_model_input", None) == "localrelay"
    assert (cli.model, cli.provider, cli.base_url) == (
        "relay-alias-model", "custom", alias_url)

    assert _boundary_round_trip(cli) == (
        "relay-alias-model", "custom", alias_url)
    assert (cli.model, cli.provider, cli.base_url) == (
        "relay-alias-model", "custom", alias_url)
    assert cli.requested_provider == "custom"
    agent_route = cli.agent.switch_calls[-1]
    assert (agent_route["new_model"], agent_route["new_provider"],
            agent_route["base_url"]) == (
        "relay-alias-model", "custom", alias_url)


def test_boundary_restores_startup_endpoint_when_only_base_url_drifted(
        _offline_route, monkeypatch):
    """Same model/provider but a foreign endpoint must still reset: the
    startup base_url is part of the boundary identity for alias startups."""
    alias_url = "http://127.0.0.1:9999/v1"
    yaml_text = (
        "model:\n  default: config-default-model\n  provider: openrouter\n"
        f"  base_url: {_OPENROUTER_URL}\n"
        "model_aliases:\n  localrelay:\n    model: relay-alias-model\n"
        f"    provider: custom\n    base_url: {alias_url}\n")
    cli = _make_startup_cli(
        monkeypatch, config_yaml=yaml_text,
        model_cfg={"default": "config-default-model", "provider": "openrouter",
                   "base_url": _OPENROUTER_URL},
        model="localrelay")
    assert (cli.model, cli.provider, cli.base_url) == (
        "relay-alias-model", "custom", alias_url)

    cli.base_url = "https://session.example/v1"
    cli.new_session(silent=True)

    assert (cli.model, cli.provider, cli.base_url) == (
        "relay-alias-model", "custom", alias_url)


def test_startup_foreign_label_alias_endpoint_survives_boundary(
        _offline_route, monkeypatch):
    """A URL-bearing alias labelled with a foreign vendor must still land back
    on its own endpoint (never the session's, never the vendor default)."""
    alias_url = "http://127.0.0.1:9998/v1"
    yaml_text = (
        "model:\n  default: config-default-model\n  provider: openrouter\n"
        f"  base_url: {_OPENROUTER_URL}\n"
        "model_aliases:\n  foreignrelay:\n    model: foreign-model\n"
        f"    provider: anthropic\n    base_url: {alias_url}\n")
    cli = _make_startup_cli(
        monkeypatch, config_yaml=yaml_text,
        model_cfg={"default": "config-default-model", "provider": "openrouter",
                   "base_url": _OPENROUTER_URL},
        model="foreignrelay")
    # Startup host-gates the foreign label to custom (never the live vendor
    # token on the alias wire); the boundary replays the alias name, which the
    # interactive /model path routes under the alias label.
    assert (cli.model, cli.base_url) == ("foreign-model", alias_url)

    startup_model, _, startup_base = _boundary_round_trip(cli)
    assert (startup_model, startup_base) == ("foreign-model", alias_url)
    assert (cli.model, cli.base_url) == ("foreign-model", alias_url)
    assert cli.provider == cli.requested_provider


def _make_mismatch_cli(monkeypatch, alias_url="http://127.0.0.1:9997/v1"):
    """Real CLI for ``--model <url-bearing alias> --provider openrouter``."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-openrouter")
    yaml_text = (
        "model:\n  default: config-default-model\n  provider: openrouter\n"
        f"  base_url: {_OPENROUTER_URL}\n"
        "model_aliases:\n  mismatchedrelay:\n    model: mismatch-model\n"
        f"    provider: anthropic\n    base_url: {alias_url}\n")
    cli = _make_startup_cli(
        monkeypatch, config_yaml=yaml_text,
        model_cfg={"default": "config-default-model", "provider": "openrouter",
                   "base_url": _OPENROUTER_URL},
        model="mismatchedrelay", provider="openrouter")
    # A custom host gets no key from the constructor seed; the first turn resolves it.
    assert cli._ensure_runtime_credentials()
    assert (cli.model, cli.provider, cli.requested_provider,
            cli.base_url, cli.api_key) == (
        "mismatch-model", "openrouter", "openrouter", alias_url, "sk-openrouter")
    return cli, alias_url


def test_startup_alias_with_mismatched_provider_keeps_endpoint(
        _offline_route, monkeypatch):
    """``--model <url-bearing alias> --provider <different provider>``: startup
    keeps the alias endpoint, so the boundary must restore it (not the
    explicit provider's default host) with the same credential startup used."""
    cli, _alias_url = _make_mismatch_cli(monkeypatch)
    startup_route = (cli.model, cli.provider, cli.requested_provider,
                     cli.base_url, cli.api_key)

    _boundary_round_trip(cli)

    assert (cli.model, cli.provider, cli.requested_provider,
            cli.base_url, cli.api_key) == startup_route
    assert cli.base_url != _OPENROUTER_URL
    assert cli.api_key != "sk-session"


def _assert_no_leaked_key_at_alias_endpoint(cli, alias_url):
    """The (endpoint, key) pair must never be the alias host with a key that
    was resolved for another endpoint (session or explicit provider)."""
    assert not (
        cli.base_url == alias_url
        and cli.api_key in ("sk-session", "sk-openrouter"))


def test_mismatched_alias_resolver_failure_keeps_consistent_route(
        _offline_route, monkeypatch):
    """Resolver blow-up during the endpoint restore must fail closed: the
    session keeps switch_model's consistent (endpoint, key) pair instead of
    sending a foreign key to the alias host."""
    import hermes_cli.runtime_provider as _rp

    cli, alias_url = _make_mismatch_cli(monkeypatch)

    def _boom(**kw):
        if kw.get("explicit_base_url") == alias_url:
            raise RuntimeError("transient credential outage")
        return {"api_key": "sk-openrouter", "base_url": _OPENROUTER_URL,
                "api_mode": "chat_completions"}

    monkeypatch.setattr(_rp, "resolve_runtime_provider", _boom)
    _boundary_round_trip(cli)

    _assert_no_leaked_key_at_alias_endpoint(cli, alias_url)
    assert cli.base_url == _OPENROUTER_URL
    assert (cli.model, cli.provider) == ("mismatch-model", "openrouter")


def test_mismatched_alias_empty_key_keeps_consistent_route(
        _offline_route, monkeypatch):
    """A resolver that returns no key for the alias endpoint must also fail
    closed — no foreign key rides to the restored host."""
    import hermes_cli.runtime_provider as _rp

    cli, alias_url = _make_mismatch_cli(monkeypatch)

    def _no_alias_key(**kw):
        if kw.get("explicit_base_url") == alias_url:
            return {"api_key": "", "base_url": alias_url,
                    "api_mode": "chat_completions"}
        return {"api_key": "sk-openrouter", "base_url": _OPENROUTER_URL,
                "api_mode": "chat_completions"}

    monkeypatch.setattr(_rp, "resolve_runtime_provider", _no_alias_key)
    _boundary_round_trip(cli)

    _assert_no_leaked_key_at_alias_endpoint(cli, alias_url)
    assert cli.base_url == _OPENROUTER_URL
    assert (cli.model, cli.provider) == ("mismatch-model", "openrouter")


def test_no_flags_boundary_uses_config_default(_offline_route, monkeypatch):
    yaml_text = (
        "model:\n  default: config-default-model\n  provider: openrouter\n"
        f"  base_url: {_OPENROUTER_URL}\n")
    cli = _make_startup_cli(
        monkeypatch, config_yaml=yaml_text,
        model_cfg={"default": "config-default-model", "provider": "openrouter",
                   "base_url": _OPENROUTER_URL})
    assert getattr(cli, "_startup_model", None) is None
    assert getattr(cli, "_startup_model_input", None) is None

    assert _boundary_round_trip(cli) == (
        "config-default-model", "openrouter", _OPENROUTER_URL)
    assert (cli.model, cli.provider, cli.base_url) == (
        "config-default-model", "openrouter", _OPENROUTER_URL)

def test_provider_only_new_session_restores_named_endpoint_without_model_drift(
        _offline_route, monkeypatch):
    """#150748 (Roffild): /new must not keep the router URL for --provider myllama.

    The model and provider can stay unchanged while a session-only endpoint
    switch replaces the URL. The launch provider's configured endpoint is the
    baseline even when no --model or --base-url was passed.
    """
    router_url = "http://router.local/api/v1"
    llama_url = "http://127.0.0.1:8080/v1"
    llama_model = "ggml-org/gemma-4-E4B-it-GGUF:Q4_0"
    router_model = "openai/gpt-6-luna"
    providers = {
        "router": {"base_url": router_url, "default_model": router_model},
        "myllama": {"base_url": llama_url, "api_key": "test-local-key",
                    "default_model": llama_model},
    }
    config_yaml = (
        "model:\n"
        f"  default: {router_model}\n"
        "  provider: custom:router\n"
        "providers:\n"
        "  router:\n"
        f"    base_url: {router_url}\n"
        f"    default_model: {router_model}\n"
        "  myllama:\n"
        f"    base_url: {llama_url}\n"
        "    api_key: test-local-key\n"
        f"    default_model: {llama_model}\n"
    )
    cli = _make_startup_cli(
        monkeypatch, config_yaml=config_yaml,
        model_cfg={"provider": "custom:router", "default": router_model},
        extra_cli_cfg={"providers": providers}, provider="myllama")
    assert (cli.model, cli.provider) == (llama_model, "myllama")
    assert cli._startup_base_url is None  # no explicit --base-url

    # A session-scoped switch changed only the endpoint; the old early return
    # compared model/provider but omitted the named provider's configured URL.
    cli.base_url = router_url
    cli.agent = _RecordingAgent()
    cli.new_session(silent=True)

    assert (cli.model, cli.provider, cli.base_url) == (
        llama_model, "myllama", llama_url)
    assert cli.agent.switch_calls[-1]["base_url"] == llama_url


# --- Gateway-backed /new: the next session.create carries the launch route ---

class _CreateRecordingClient:
    """Scripted gateway: records session.create params, answers with a fresh session."""

    def __init__(self):
        import asyncio

        self.events = asyncio.Queue()
        self.creates = []

    async def rpc(self, method, *, _timeout=None, **params):
        if method == "session.create":
            self.creates.append(params)
            sid = f"local-{len(self.creates)}"
            return {"session_id": sid, "stored_session_id": sid, "messages": [], "revision": 1,
                    "execution_generation": 0, "subscription_id": "sub-" + sid, "info": {"model": "m"}}
        return {"status": "ok"}


@pytest.fixture
def _gateway_store():
    from contextlib import asynccontextmanager

    from hermes_cli.gateway_connection import GatewayConnection
    from hermes_cli.gateway_session_store import GatewaySessionStore

    client = _CreateRecordingClient()

    @asynccontextmanager
    async def connect():
        yield client

    conn = GatewayConnection(connect=connect)
    conn.start(5)
    yield GatewaySessionStore(conn), client
    conn.close()


_ROFFILD_ROUTER_URL = "http://router.local/api/v1"
_ROFFILD_LLAMA_URL = "http://127.0.0.1:8080/v1"
_ROFFILD_LLAMA_MODEL = "ggml-org/gemma-4-E4B-it-GGUF:Q4_0"
_ROFFILD_ROUTER_MODEL = "openai/gpt-6-luna"


def _roffild_cli(monkeypatch, **flags):
    """#150748's config: a router default plus a named local ``myllama`` entry."""
    providers = {
        "router": {"base_url": _ROFFILD_ROUTER_URL, "default_model": _ROFFILD_ROUTER_MODEL},
        "myllama": {"base_url": _ROFFILD_LLAMA_URL, "api_key": "test-local-key",
                    "default_model": _ROFFILD_LLAMA_MODEL},
    }
    config_yaml = (
        "model:\n"
        f"  default: {_ROFFILD_ROUTER_MODEL}\n"
        "  provider: custom:router\n"
        "providers:\n"
        "  router:\n"
        f"    base_url: {_ROFFILD_ROUTER_URL}\n"
        f"    default_model: {_ROFFILD_ROUTER_MODEL}\n"
        "  myllama:\n"
        f"    base_url: {_ROFFILD_LLAMA_URL}\n"
        "    api_key: test-local-key\n"
        f"    default_model: {_ROFFILD_LLAMA_MODEL}\n"
    )
    return _make_startup_cli(
        monkeypatch, config_yaml=config_yaml,
        model_cfg={"provider": "custom:router", "default": _ROFFILD_ROUTER_MODEL},
        extra_cli_cfg={"providers": providers}, **flags)


def test_provider_only_launch_is_gateway_session_policy(_offline_route, monkeypatch):
    """#150748: a typed --provider without -m must reach session.create as a provider-only pick (main's
    contract: the owner fills the entry default, never alias-decoded like a typed -m); dropped, the
    gateway opens the profile's router route instead."""
    from hermes_cli.cli_init_mixin import _gateway_launch

    cli = _roffild_cli(monkeypatch, provider="myllama")
    assert cli.model == _ROFFILD_LLAMA_MODEL  # the CLI's own view still resolves the entry default (#86978)
    launch = _gateway_launch(cli)
    assert (launch["provider"], launch["model"]) == ("myllama", None)
    assert cli._startup_launch_route == {"provider": "myllama"}

    # No route flags: the gateway resolves the profile default, as before.
    plain = _roffild_cli(monkeypatch)
    assert (_gateway_launch(plain)["provider"], _gateway_launch(plain)["model"]) == (None, None)
    assert plain._startup_launch_route == {}
    auto = _roffild_cli(monkeypatch, provider="auto")
    assert _gateway_launch(auto)["provider"] is None and auto._startup_launch_route == {}


def test_gateway_new_session_reopens_on_the_startup_route(_offline_route, monkeypatch, _gateway_store):
    """#74329 on a gateway store: /new is a session.create, so the startup route must ride it. A
    session-scoped switch (and the ended -m override) must not change what the next session runs."""
    store, client = _gateway_store
    cli = _roffild_cli(monkeypatch, provider="myllama")
    cli._session_db, cli._gateway_session_open = store, True
    # A /model --session switch to the router, then /new.
    cli.model, cli.provider, cli.base_url = _ROFFILD_ROUTER_MODEL, "custom:router", _ROFFILD_ROUTER_URL
    cli._explicit_provider, cli._explicit_base_url = "custom:router", _ROFFILD_ROUTER_URL

    cli._new_session_id(None)

    created = client.creates[-1]
    assert created["provider"] == "myllama"
    assert "model" not in created and "base_url" not in created and "api_key" not in created


def test_gateway_new_session_keeps_explicit_model_endpoint_and_launch_key(
        _offline_route, monkeypatch, _gateway_store):
    store, client = _gateway_store
    cli = _make_startup_cli(
        monkeypatch, config_yaml="model:\n  default: config-default-model\n  provider: openrouter\n",
        model_cfg={"provider": "openrouter", "default": "config-default-model"},
        model="startup-model", base_url="https://startup.example/v1", api_key="sk-launch")
    cli._session_db, cli._gateway_session_open = store, True
    store.connection.launch_api_key = "sk-launch"  # what open_session recorded at startup
    cli._explicit_model_override = False  # main clears it at every /new
    cli._explicit_base_url, cli._explicit_api_key = "https://session.example/v1", "sk-session"

    cli._new_session_id(None)

    created = client.creates[-1]
    assert (created["model"], created["base_url"], created["api_key"]) == (
        "startup-model", "https://startup.example/v1", "sk-launch")


def test_gateway_new_session_without_launch_flags_stays_on_the_profile_default(
        _offline_route, monkeypatch, _gateway_store):
    store, client = _gateway_store
    cli = _roffild_cli(monkeypatch)
    cli._session_db, cli._gateway_session_open = store, True

    cli._new_session_id(None)

    assert not {"model", "provider", "base_url", "api_key"} & set(client.creates[-1])


def test_gateway_new_session_follows_a_changed_default_alias(_offline_route, monkeypatch, _gateway_store):
    """An unflagged launch on a URL-bearing ``model.default`` alias: that route is config, not a launch
    choice, so /new leaves it to the gateway and follows a default that changed since the launch."""
    import os
    from pathlib import Path

    from hermes_cli.cli_init_mixin import _gateway_launch

    def config(default):
        return (f"model:\n  default: {default}\n  provider: custom\n"
                "model_aliases:\n"
                "  oldrelay:\n    model: old-relay-model\n    provider: custom\n"
                "    base_url: https://old-relay.example/v1\n"
                "  newrelay:\n    model: new-relay-model\n    provider: custom\n"
                "    base_url: https://new-relay.example/v1\n")

    store, client = _gateway_store
    cli = _make_startup_cli(monkeypatch, config_yaml=config("oldrelay"),
                            model_cfg={"provider": "custom", "default": "oldrelay"})
    # The first session still opens on the alias's whole route.
    launch = _gateway_launch(cli)
    assert (launch["model"], launch["base_url"]) == ("old-relay-model", "https://old-relay.example/v1")
    assert cli._startup_launch_route == {}

    cli._session_db, cli._gateway_session_open = store, True
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(config("newrelay"))
    cli._new_session_id(None)

    assert not {"model", "provider", "base_url", "api_key"} & set(client.creates[-1])
