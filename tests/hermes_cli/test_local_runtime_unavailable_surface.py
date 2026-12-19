"""A down managed local model server is reported as itself, never as a credential problem.

With the main model on the managed llama.cpp runtime and no server serving, the readiness probe
and a turn's resolution failure must say "local server down" in a structured way, so clients keep
the app open with that error instead of opening provider sign-in or offering "Update API key".
"""
from __future__ import annotations

import json

import pytest

from hermes_constants import get_hermes_home


@pytest.fixture
def llamacpp_home(monkeypatch):
    from hermes_cli.local_runtime import detect
    from tui_gateway import server

    # The TUI captures its launch home at import; each parametrized case has a fresh home.
    monkeypatch.setattr(server, "_hermes_home", get_hermes_home())

    def write(local_runtime: dict, **config_overrides) -> None:
        home = get_hermes_home()
        home.mkdir(parents=True, exist_ok=True)
        config = {"model": {"provider": "llamacpp", "default": "local-qwen"},
                  "local_runtime": local_runtime, **config_overrides}
        (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")

    # No external llama-server on this machine may answer for the managed one.
    monkeypatch.setattr(detect, "detect_server", lambda extra_ports=(): None)
    return write


def _resolution_error():
    from hermes_cli.config import load_config
    from hermes_cli.runtime_provider import resolve_runtime_with_fallback

    with pytest.raises(ValueError) as caught:
        resolve_runtime_with_fallback(load_config(), requested="llamacpp", target_model="local-qwen")
    return caught.value


def test_resolution_uses_configured_fallback_when_local_server_is_down(llamacpp_home):
    from hermes_cli.config import load_config
    from hermes_cli.runtime_provider import resolve_runtime_with_fallback

    backup = {"provider": "custom", "model": "backup-model", "base_url": "http://127.0.0.1:43210/v1"}
    llamacpp_home({"enabled": True}, fallback_providers=[backup])

    runtime, entry = resolve_runtime_with_fallback(load_config(), requested="llamacpp", target_model="local-qwen")

    assert entry == backup
    assert runtime["provider"] == backup["provider"]
    assert runtime["base_url"] == backup["base_url"]


_BACKUP = {
    "provider": "custom",
    "model": "backup-model",
    "base_url": "http://127.0.0.1:43210/v1",
    "api_key": "backup-key",
}
_DEAD_LOCAL = {"provider": "llamacpp", "model": "dead-backup"}


def _tui_route():
    from tui_gateway import server

    return server._resolve_agent_model_runtime(None, None)


def _cli_shell(chain):
    from hermes_cli.cli_agent_setup_mixin import CLIAgentSetupMixin

    shell = CLIAgentSetupMixin.__new__(CLIAgentSetupMixin)
    shell._fallback_model = chain
    shell.model = "local-qwen"
    shell.requested_provider = shell.provider = "llamacpp"
    shell._explicit_api_key = shell.api_key = "primary-key"
    shell._explicit_base_url = None
    shell.base_url = "http://127.0.0.1:43209/v1"
    shell.api_mode = "chat_completions"
    shell.acp_command, shell.acp_args = None, []
    shell.agent = None
    shell.tool_progress_mode = "off"
    # The fallback route is the contract here, not reasoning/default-model normalization.
    shell._explicit_reasoning_config = {"effort": "medium"}
    shell._normalize_model_for_provider = lambda provider: False
    return shell


def _cron_route(job=None):
    from cron.scheduler import _CronJobConfig, _resolve_job_runtime
    from hermes_cli.config import load_config

    config = load_config()
    runtime, model = _resolve_job_runtime(
        job or {}, "job", _CronJobConfig(config, "local-qwen", config["model"], ""))
    return model, runtime


def _assert_backup_route(model, runtime):
    assert model == _BACKUP["model"]
    assert runtime["provider"] == _BACKUP["provider"]
    assert runtime["base_url"] == _BACKUP["base_url"]
    assert runtime["api_key"] == _BACKUP["api_key"]


@pytest.mark.parametrize("surface", ["tui", "cli", "cron"])
@pytest.mark.parametrize("enabled", [True, False], ids=["down", "off"])
@pytest.mark.parametrize("dead_first", [False, True], ids=["backup", "dead-rung-first"])
def test_every_surface_walks_the_chain_when_local_server_is_down(
        llamacpp_home, surface, enabled, dead_first, caplog):
    chain = [_DEAD_LOCAL, _BACKUP] if dead_first else [_BACKUP]
    llamacpp_home({"enabled": enabled}, fallback_providers=chain)

    if surface == "cli":
        shell = _cli_shell(chain)
        assert shell._ensure_runtime_credentials() is True
        assert shell.requested_provider == _BACKUP["provider"]
        _assert_backup_route(shell.model, vars(shell))
    else:
        model, runtime = _tui_route() if surface == "tui" else _cron_route()
        _assert_backup_route(model, runtime)

    assert "auth failed" not in caplog.text


@pytest.mark.parametrize("surface", ["tui", "cli", "cron"])
@pytest.mark.parametrize("dead_backup", [False, True], ids=["no-backup", "dead-backup"])
def test_every_surface_preserves_local_failure_when_no_backup_resolves(
        llamacpp_home, surface, dead_backup, capsys):
    from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError

    chain = [_DEAD_LOCAL] if dead_backup else []
    llamacpp_home({"enabled": True}, fallback_providers=chain)

    if surface == "cli":
        shell = _cli_shell(chain)
        assert shell._ensure_runtime_credentials() is False
        assert (shell.requested_provider, shell.model) == ("llamacpp", "local-qwen")
        assert shell.api_key == "primary-key"
        assert not shell._credentials_terminal
        assert not shell._credentials_rate_limited
        assert "local model server isn't running" in capsys.readouterr().err
    elif surface == "tui":
        with pytest.raises(LocalRuntimeUnavailableError, match="local model server isn't running") as caught:
            _tui_route()
        assert caught.value.retryable is True
    else:
        with pytest.raises(RuntimeError, match="local model server isn't running") as caught:
            _cron_route()
        assert isinstance(caught.value.__cause__, LocalRuntimeUnavailableError)
        assert caught.value.__cause__.retryable is True


@pytest.mark.parametrize("job", [{"provider": "llamacpp"}, {"model": "local-qwen"}],
                         ids=["provider-pin", "model-pin"])
def test_pinned_cron_job_does_not_use_global_fallback(llamacpp_home, job):
    from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError

    llamacpp_home({"enabled": True}, fallback_providers=[_BACKUP])

    with pytest.raises(RuntimeError, match="local model server isn't running") as caught:
        _cron_route(job)
    assert isinstance(caught.value.__cause__, LocalRuntimeUnavailableError)


def test_cli_explicit_switch_does_not_use_fallback(llamacpp_home, capsys):
    llamacpp_home({"enabled": True}, fallback_providers=[_BACKUP])
    shell = _cli_shell([_BACKUP])

    assert shell._ensure_runtime_credentials(allow_fallback=False) is False
    assert (shell.requested_provider, shell.model) == ("llamacpp", "local-qwen")
    assert shell.api_key == "primary-key"
    assert "local model server isn't running" in capsys.readouterr().err


def test_tui_fallback_does_not_reuse_session_endpoint_or_key(llamacpp_home):
    from tui_gateway import server

    llamacpp_home({"enabled": True}, fallback_providers=[_BACKUP])
    model, runtime = server._resolve_agent_model_runtime({
        "provider": "llamacpp",
        "model": "local-qwen",
        "base_url": "http://127.0.0.1:43209/v1",
        "api_key": "primary-key",
    }, None)

    _assert_backup_route(model, runtime)


@pytest.mark.parametrize("enabled", [False, True])
def test_runtime_check_names_a_down_local_server(llamacpp_home, enabled):
    from hermes_cli.runtime_readiness import readiness_failure

    llamacpp_home({"enabled": enabled})
    answer = readiness_failure(_resolution_error())

    assert answer["ok"] is False
    assert answer["error_code"] == "local_runtime_unavailable"
    assert "local model server" in answer["error"]


def test_runtime_check_leaves_other_failures_uncoded():
    from hermes_cli.runtime_readiness import readiness_failure

    assert readiness_failure(ValueError("No usable credentials found for openrouter.")) == {
        "ok": False, "error": "No usable credentials found for openrouter."}


@pytest.mark.parametrize("enabled", [False, True])
def test_turn_failure_is_an_endpoint_failure_not_a_rejected_key(llamacpp_home, enabled):
    from agent.error_surface import build_error_surface_from_result
    from gateway.config import Platform
    from gateway.run_turn_runner import _resolution_failure_reply

    llamacpp_home({"enabled": enabled})
    exc = _resolution_error()
    text, reason, retryable = _resolution_failure_reply(exc, Platform.TELEGRAM)

    # Switched on but not serving yet is worth a retry; switched off is not.
    assert (reason, retryable) == ("local_runtime_unavailable", enabled)
    assert str(exc) in text
    surface = build_error_surface_from_result(
        {"failed": True, "error": str(exc), "failure_reason": reason, "failure_retryable": retryable},
        provider="llamacpp")
    assert surface["layer"] == "endpoint"
    assert surface["code"] == "local_runtime_unavailable"
    assert "auth_kind" not in surface


@pytest.mark.parametrize("enabled", [False, True])
def test_chat_text_names_the_local_server_and_no_desktop_only_pane(llamacpp_home, enabled):
    """The messaging reply and the TUI/dashboard turn text both name the local model server, and
    neither points at Settings → Providers → Local models, a pane only the Desktop app has."""
    from agent.error_surface import build_error_surface_from_result
    from gateway.config import Platform
    from gateway.run_turn_runner import _resolution_failure_reply
    from tui_gateway.user_messages import turn_error_text

    llamacpp_home({"enabled": enabled})
    exc = _resolution_error()
    reply, reason, retryable = _resolution_failure_reply(exc, Platform.TELEGRAM)
    surface = build_error_surface_from_result(
        {"failed": True, "error": str(exc), "failure_reason": reason, "failure_retryable": retryable},
        provider="llamacpp")
    tui = turn_error_text(str(exc), surface, recoverable=retryable)

    title = tui.splitlines()[0]
    assert "local model server" in title
    assert "custom model endpoint" not in tui
    for text in (reply, tui):
        assert "local model server" in text
        assert "Settings" not in text
        assert "/model" in text


@pytest.mark.parametrize("enabled", [False, True])
def test_chat_text_suggests_retry_only_while_the_server_can_come_up(llamacpp_home, enabled):
    """A switched-off server never comes up on its own: the TUI/dashboard text (built from the
    error surface, as a turn builds it) names where to start it, never /retry."""
    from agent.error_surface import build_error_surface_from_result
    from tui_gateway.user_messages import turn_error_text

    llamacpp_home({"enabled": enabled})
    exc = _resolution_error()
    surface = build_error_surface_from_result(
        {"failed": True, "error": str(exc), "failure_reason": exc.error_code, "failure_retryable": exc.retryable},
        provider="llamacpp")
    hint = turn_error_text(str(exc), surface).splitlines()[-1]

    assert ("/retry" in hint) is enabled
    if not enabled:
        assert "hermes model" in hint and "/model" in hint
        # Surface-neutral: the backend sentence names the terminal path too, not only the Desktop app.
        assert "hermes model" in str(exc)
