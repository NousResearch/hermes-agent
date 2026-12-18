from dataclasses import asdict
from pathlib import Path

import pytest

import hermes_cli.auth
import hermes_cli.auth_plugin_providers
import providers
from agent.credential_pool.logins import ExternalLogins
from providers import ExternalProcess, ModelProvider


@pytest.fixture
def cli_provider(request: pytest.FixtureRequest) -> ModelProvider:
    name = "test-external-logins"
    provider = ModelProvider(name, ExternalProcess("synthetic-cli", args=("--stdio",)))
    provider.register()
    request.addfinalizer(lambda: (
        providers._REGISTRY.pop(name, None),
        hermes_cli.auth.PROVIDER_REGISTRY.pop(name, None),
        hermes_cli.auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(name),
    ))
    return provider


def test_a_signed_out_login_leaves_rotation_until_it_is_reinstated(
    cli_provider: ModelProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    logins = cli_provider.logins()
    work = logins.add("synthetic-token-work", label="work", kind="token")
    home = logins.add(f"dir:{tmp_path}", label="home", kind="config_dir", login_dir=str(tmp_path), priority=0)

    assert [(login.label, login.state) for login in logins.logins()] == [("home", "active"), ("work", "ready")]
    assert home.login_dir == str(tmp_path)
    assert "synthetic-token-work" not in asdict(work).values()

    with pytest.raises(ValueError, match="login ID"):
        logins.sign_out("", "missing identity")
    logins.sign_out(home.id, "synthetic sign-out")
    assert [(login.label, login.state) for login in logins.logins()] == [("home", "signed_out"), ("work", "active")]

    assert logins.reinstate(home.id) is True
    assert {login.label: login.state for login in logins.logins()}["home"] != "signed_out"

    with pytest.raises(ValueError, match="not a registered external-process provider"):
        ExternalLogins("openrouter")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "other"))
    with pytest.raises(RuntimeError, match="profile"):
        logins.logins()


def test_registered_transports_use_the_native_client_and_environment_resolver(cli_provider: ModelProvider) -> None:
    from agent.acp_client import ACPClient

    process = providers.get_provider_profile(cli_provider.name)
    assert process and process.auth_type == "external_process" and process.process_command == "synthetic-cli"
    client = process.create_client()
    assert isinstance(client, ACPClient)
    client.close()
    api = providers.get_provider_profile("arcee-ai")
    assert api and api.name == "arcee" and api.env_vars == ("ARCEEAI_API_KEY",)
    assert api.base_url == "https://api.arcee.ai/api/v1" and api.create_client() is None
