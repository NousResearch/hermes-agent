"""An external-process (ACP) provider can ship from outside this tree.

The known-provider gate, the binary, the argv and the env var names used to be
spelled out for one vendor, so a profile registered from a plugin died with
"Unknown provider" before any client was built. This registers a provider the
way a standalone package does — before importing ``hermes_cli`` — and walks the
real resolution path.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from providers import register_provider
from providers.base import ProviderProfile


class _AcmeACPProfile(ProviderProfile):
    def create_client(self, **kwargs):
        return ("acme-client", kwargs)

    def fetch_models(self, **kwargs):
        return None


register_provider(
    _AcmeACPProfile(
        name="acme-acp",
        aliases=("acme",),
        display_name="Acme ACP",
        base_url="acp://acme",
        auth_type="external_process",
        process_command="acme-cli",
        process_args=("--acp",),
        process_command_env_vars=("ACME_CLI_PATH",),
        process_args_env_var="ACME_ACP_ARGS",
    )
)


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("acme-cli", "custom-acme"):
        exe = bindir / (name + ".exe" if os.name == "nt" else name)
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    return bindir


def test_an_out_of_tree_external_process_provider_resolves_end_to_end(fake_cli, monkeypatch):
    from hermes_cli.auth import PROVIDER_REGISTRY, resolve_external_process_provider_credentials, resolve_provider
    from hermes_cli.runtime_provider import resolve_runtime_provider

    assert PROVIDER_REGISTRY["acme"] is PROVIDER_REGISTRY["acme-acp"]
    assert PROVIDER_REGISTRY["acme-acp"].auth_type == "external_process"
    assert resolve_provider("acme") == "acme-acp"

    creds = resolve_external_process_provider_credentials("acme-acp")
    assert Path(creds["command"]) == fake_cli / ("acme-cli.exe" if os.name == "nt" else "acme-cli")
    assert (creds["args"], creds["api_key"]) == (["--acp"], "acme-acp")

    monkeypatch.setenv("ACME_CLI_PATH", str(fake_cli / ("custom-acme.exe" if os.name == "nt" else "custom-acme")))
    monkeypatch.setenv("ACME_ACP_ARGS", "--acp=true --verbose")
    creds = resolve_external_process_provider_credentials("acme-acp")
    assert (creds["command"], creds["args"]) == (str(fake_cli / ("custom-acme.exe" if os.name == "nt" else "custom-acme")), ["--acp=true", "--verbose"])

    runtime = resolve_runtime_provider(requested="acme", target_model="acme")
    assert (runtime["provider"], runtime["base_url"], runtime["source"]) == ("acme-acp", "acp://acme", "process")


def test_a_pooled_login_reaches_every_client_of_an_external_process_provider(fake_cli):
    """`hermes auth add <provider>` rows for an agent CLI: the main runtime keeps its launch command and carries the
    pool (so a usage limit rotates), and the auxiliary client (titles, compression) gets the same row, not the
    placeholder that makes the CLI fall back to its default login (another account, or none)."""
    from agent.auxiliary_client import resolve_provider_client
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider

    load_pool("acme-acp").add_entry(PooledCredential(
        provider="acme-acp", id="work01", label="work", auth_type=AUTH_TYPE_OAUTH, priority=0,
        source="manual:acme_login", access_token="acme-login:/logins/work", base_url="acp://acme"))

    runtime = resolve_runtime_provider(requested="acme", target_model="acme")
    assert Path(runtime["command"]) == fake_cli / ("acme-cli.exe" if os.name == "nt" else "acme-cli")
    assert (runtime["api_key"], runtime["args"]) == ("acme-login:/logins/work", ["--acp"])
    assert runtime["credential_pool"].provider == "acme-acp"

    client, _model = resolve_provider_client("acme-acp", model="acme")
    assert client[1]["api_key"] == "acme-login:/logins/work"
