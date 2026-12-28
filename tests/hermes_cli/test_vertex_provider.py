"""Tests for Vertex AI runtime-provider resolution and profile registration.

Covers: provider-profile registration + aliases, alias canonicalization,
resolve_runtime_provider(vertex) minting an OAuth token, and the friendly
AuthError when credentials can't be resolved. No network calls.
"""

from __future__ import annotations

import pytest
from openai import OpenAI

from tests.fakes.gemini_profile import FakeNativeClient, install_gemini_plugin


def test_resolve_runtime_provider_raises_autherror_when_unresolved(monkeypatch):
    import agent.vertex_adapter as va
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import AuthError

    monkeypatch.setattr(va, "get_vertex_config", lambda: (None, None))
    with pytest.raises(AuthError):
        rp.resolve_runtime_provider(requested="vertex")


def test_vertex_registered_in_provider_registry():
    """PROVIDER_REGISTRY (hermes_cli.auth) is what agent/auxiliary_client.py's
    resolve_provider_client() looks up before dispatching on auth_type. Without
    an entry here, the ``elif pconfig.auth_type == "vertex":`` branch there is
    unreachable dead code — every auxiliary Vertex call (vision, title
    generation, MoA reference/aggregator slots, ...) fails at the
    ``pconfig is None`` guard before ever reaching it."""
    from hermes_cli.auth import PROVIDER_REGISTRY

    cfg = PROVIDER_REGISTRY.get("vertex")
    assert cfg is not None
    assert cfg.auth_type == "vertex"


def test_vertex_registered_in_hermes_overlays():
    """hermes_cli.providers.get_provider("vertex") backs
    _preserve_provider_with_base_url() in agent/auxiliary_client.py, which
    decides whether a MoA slot's resolved Vertex (base_url, api_key) pair
    keeps its "vertex" provider identity or silently collapses to "custom" —
    losing the identity _refresh_provider_credentials() needs to re-mint an
    expired OAuth2 token on a 401."""
    from hermes_cli.providers import get_provider

    resolved = get_provider("vertex")
    assert resolved is not None
    assert resolved.auth_type == "vertex"


class _CountingCreds:
    """google-auth Credentials stand-in: every refresh() is one OAuth JWT exchange (a mint)."""

    def __init__(self, mints: list):
        self.token, self.expired, self.expiry, self._mints = None, False, None, mints

    def refresh(self, _request):
        self._mints.append(1)
        self.token = f"ya29.minted-{len(self._mints)}"


def _vertex_cli_shell(monkeypatch, tmp_path, *, loadable: bool):
    import types

    import agent.vertex_adapter as va
    from hermes_cli.cli_agent_setup_mixin import CLIAgentSetupMixin

    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    mints: list = []
    sa = tmp_path / "sa.json"
    sa.write_text('{"project_id": "sa-proj"}')
    va._creds_cache.clear()
    monkeypatch.setattr(va, "_ensure_google_auth", lambda: True)
    request_mod = types.SimpleNamespace(Request=lambda: None)
    monkeypatch.setattr(va, "google", types.SimpleNamespace(auth=types.SimpleNamespace(
        transport=types.SimpleNamespace(requests=request_mod))), raising=False)
    monkeypatch.setattr(va, "_resolve_credentials_path", lambda explicit=None: str(sa))
    monkeypatch.setattr(va, "_vertex_config", lambda: {"region": "us-central1"})
    monkeypatch.setattr(va, "_load_credentials",
                        lambda path, raw: (_CountingCreds(mints), "sa-proj") if loadable else None)

    shell = CLIAgentSetupMixin.__new__(CLIAgentSetupMixin)
    shell.model, shell.requested_provider = "google/gemini-3-flash-preview", "vertex"
    shell._explicit_api_key = shell._explicit_base_url = None
    shell._fallback_model = []
    shell.tool_progress_mode = "off"
    shell.agent = shell.api_key = shell.base_url = shell.provider = shell.acp_command = None
    shell.api_mode, shell.acp_args = "chat_completions", []
    shell._normalize_model_for_provider = lambda _provider: False
    shell._maybe_print_free_tier_available_notice = lambda: None
    return shell, mints


def test_gateway_backed_cli_resolves_vertex_route_without_minting(monkeypatch, tmp_path):
    """The classic CLI is a thin client: the gateway session mints the Vertex token for the turn it
    runs. Resolving the CLI's route must not run a second OAuth exchange per launch."""
    shell, mints = _vertex_cli_shell(monkeypatch, tmp_path, loadable=True)

    assert shell._ensure_runtime_credentials() is True
    assert mints == [], "the CLI process minted a Vertex token the gateway mints again"
    assert shell.provider == "vertex"
    assert shell.base_url == (
        "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/sa-proj/locations/us-central1/endpoints/openapi")
    assert callable(shell.api_key)
    # A caller that really sends from this process still gets a token, minted once and reused.
    assert shell.api_key() == shell.api_key() == "ya29.minted-1"
    assert mints == [1]


def test_gateway_backed_cli_keeps_vertex_credential_failure_copy(monkeypatch, tmp_path, capsys):
    """Unloadable Vertex credentials still fail in the CLI with main's actionable copy."""
    shell, mints = _vertex_cli_shell(monkeypatch, tmp_path, loadable=False)

    assert shell._ensure_runtime_credentials() is False
    err = capsys.readouterr().err
    assert "Vertex AI credentials could not be resolved" in err and "VERTEX_CREDENTIALS_PATH" in err, err
    assert mints == []


_ROOT = "https://aiplatform.googleapis.com/v1beta1/projects/my-gcp-project/locations/global"
_NATIVE, _OPENAPI = f"{_ROOT}/publishers/google", f"{_ROOT}/endpoints/openapi"
_GEMINI, _LLAMA = "google/gemini-3.8-flash", "meta/llama-4-maverick"


@pytest.mark.parametrize(("plugin", "target", "path"), [
    ("capable", _GEMINI, "/publishers/google"), ("capable", _LLAMA, "/endpoints/openapi"),
    ("legacy", _GEMINI, "/endpoints/openapi"), ("absent", _GEMINI, "/endpoints/openapi"),
])
def test_runtime_base_follows_the_target_model_not_the_config_default(monkeypatch, plugin, target, path):
    import agent.vertex_adapter as va
    from hermes_cli import runtime_provider as rp

    install_gemini_plugin(monkeypatch, plugin)
    monkeypatch.setattr(va, "get_vertex_config", lambda: ("ya29.token", _OPENAPI))
    monkeypatch.setattr(rp, "_get_model_config", lambda: {"default": _LLAMA if target == _GEMINI else _GEMINI})
    runtime = rp.resolve_runtime_provider(requested="vertex", target_model=target)
    assert runtime["base_url"] == _ROOT + path


def _agent(model):
    from types import SimpleNamespace

    return SimpleNamespace(provider="vertex", model=model, api_mode="chat_completions",
                           _client_log_context=lambda: "", _build_keepalive_http_client=lambda *_a, **_k: None)


@pytest.mark.parametrize("stale_base", [_NATIVE, _OPENAPI])
@pytest.mark.parametrize(("plugin", "model", "native"), [
    ("capable", _GEMINI, True), ("capable", _LLAMA, False), ("legacy", _GEMINI, False), ("absent", _GEMINI, False),
])
def test_main_client_serves_the_current_model(monkeypatch, stale_base, plugin, model, native):
    """Whatever base the kwargs were captured with, and with the callable key of ``deferred_token_mint``."""
    from agent.agent_runtime_helpers import create_openai_client

    def token() -> str:
        raise AssertionError("building a client must not mint a token")

    install_gemini_plugin(monkeypatch, plugin)
    kwargs = {"api_key": token, "base_url": stale_base}
    client = create_openai_client(_agent(model), kwargs, reason="test", shared=False)
    assert isinstance(client, FakeNativeClient if native else OpenAI)
    assert str(client.base_url).rstrip("/") == (_NATIVE if native else _OPENAPI)
    if native:
        assert client.api_key is token
    assert kwargs["base_url"] == stale_base, "the caller's kwargs are read-only"


def test_native_client_failure_is_not_replaced_by_an_openai_client(monkeypatch):
    import providers
    from agent.agent_runtime_helpers import create_openai_client

    install_gemini_plugin(monkeypatch, "capable")

    def broken(**_kwargs):
        raise RuntimeError("native client failed")

    monkeypatch.setattr(providers.get_provider_profile("gemini"), "create_client", broken)
    with pytest.raises(RuntimeError, match="native client failed"):
        create_openai_client(_agent(_GEMINI), {"api_key": "ya29.t", "base_url": _NATIVE}, reason="test", shared=False)


@pytest.mark.parametrize("base", [_NATIVE, _OPENAPI])
def test_request_body_matches_the_client_that_sends_it(monkeypatch, base):
    import providers

    vertex = providers.get_provider_profile("vertex")
    call = {"model": _GEMINI, "base_url": base, "reasoning_config": {"enabled": True, "effort": "high"}}

    install_gemini_plugin(monkeypatch, "capable")
    assert vertex.build_extra_body(**call) == {"thinking_config": {"native": _NATIVE}}
    assert vertex.implicit_max_output_tokens(model=_GEMINI, base_url=base) == 65_535
    assert vertex.implicit_max_output_tokens(model=_LLAMA, base_url=base) is None

    install_gemini_plugin(monkeypatch, "absent")
    assert vertex.build_extra_body(**call) == {
        "extra_body": {"google": {"thinking_config": {"include_thoughts": True, "thinking_level": "high"}}}}
    assert vertex.implicit_max_output_tokens(model=_GEMINI, base_url=base) is None


@pytest.mark.parametrize(("plugin", "model", "expected"), [
    ("capable", _GEMINI, _NATIVE), ("capable", _LLAMA, _OPENAPI), ("legacy", _GEMINI, _OPENAPI),
])
def test_401_refresh_keeps_the_model_on_its_endpoint(monkeypatch, plugin, model, expected):
    import agent.vertex_adapter as va
    from agent.client_lifecycle import ClientLifecycleMixin

    install_gemini_plugin(monkeypatch, plugin)
    monkeypatch.setattr(va, "get_vertex_config", lambda: ("ya29.fresh", _OPENAPI))
    agent, adopted = _agent(model), []
    agent._adopt_openai_credentials = lambda token, base, *, reason: adopted.append((token, base)) or True
    assert ClientLifecycleMixin._try_refresh_vertex_client_credentials(agent) is True
    assert adopted == [("ya29.fresh", expected)]
