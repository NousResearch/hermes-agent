"""External-process picker hints use the profile's existing auth evidence (#166755)."""

import json
import os
from pathlib import Path

import pytest

from hermes_cli import auth, models, models_catalog_static
from hermes_cli.inventory import ConfigContext, _apply_picker_hints, build_model_options_payload
from providers.base import ProviderProfile


@pytest.fixture
def picker_profile(tmp_path, monkeypatch):
    import providers

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("model:\n  provider: picker-acp\n  default: acme-model\n")
    credential = tmp_path / "credential"
    executable = tmp_path / ("acme.exe" if os.name == "nt" else "acme")
    executable.write_bytes(b"")
    executable.chmod(0o755)

    class PickerProfile(ProviderProfile):
        readable_evidence = True

        def external_auth_evidence(self):
            if not self.readable_evidence:
                return None
            return credential.exists(), str(credential) if credential.exists() else None

    profile = PickerProfile(
        name="picker-acp", auth_type="external_process", base_url="acp://acme",
        process_command=str(executable), fallback_models=("acme-model",),
    )
    monkeypatch.setitem(providers._REGISTRY, profile.name, profile)
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    monkeypatch.setitem(auth.PROVIDER_REGISTRY, profile.name, auth.ProviderConfig(
        profile.name, "Acme ACP", profile.auth_type, inference_base_url=profile.base_url,
    ))
    catalog = [models_catalog_static.ProviderEntry(profile.name, "Acme ACP", "fixture")]
    monkeypatch.setattr(models, "CANONICAL_PROVIDERS", catalog)
    monkeypatch.setattr(models_catalog_static, "CANONICAL_PROVIDERS", catalog)
    context = ConfigContext(
        current_provider=profile.name, current_model="acme-model", current_base_url="",
        user_providers={}, custom_providers=[],
    )
    return profile, credential, context


@pytest.mark.parametrize("verified", [False, True, None])
def test_model_options_carries_existing_external_auth_evidence(picker_profile, verified):
    profile, credential, context = picker_profile
    if verified is True:
        credential.write_text("fixture login evidence")
    profile.readable_evidence = verified is not None
    status = auth.get_external_process_provider_status(profile.name)
    expected = verified is not False
    assert status["configured"] is True
    assert status["auth_verified"] is expected

    payload = json.loads(json.dumps(build_model_options_payload(context, explicit_only=True)))
    row = next(row for row in payload["providers"] if row["slug"] == profile.name)
    assert row["models"] == ["acme-model"]
    assert row["authenticated"] is expected
    assert row["auth_type"] == "external_process"


def test_external_hints_refresh_stale_flags_without_changing_other_auth_types(picker_profile):
    profile, credential, _context = picker_profile
    external = {"slug": profile.name, "models": ["acme-model"], "authenticated": True}
    api = {"slug": "api-control", "models": ["other-model"], "authenticated": False}
    _apply_picker_hints([external, api])
    assert external["authenticated"] is False
    assert api == {"slug": "api-control", "models": ["other-model"], "authenticated": False}

    credential.write_text("fixture login evidence")
    _apply_picker_hints([external, api])
    assert external["authenticated"] is True
    assert external["models"] == ["acme-model"]
    assert api["authenticated"] is False


def test_a_signed_out_row_names_its_next_step_and_a_tcp_agent_stays_selectable(picker_profile, monkeypatch):
    """A disabled picker row says how to enable it (the TUI ignores Enter on it); an ``acp+tcp://`` agent has
    no local binary or token store to read, and stays selectable like a resolving binary."""
    import providers

    profile, _credential, _context = picker_profile
    row = {"slug": profile.name, "models": ["acme-model"]}
    _apply_picker_hints([row])
    assert row["authenticated"] is False and "sign in" in row["warning"]

    tcp = ProviderProfile(name="picker-tcp", auth_type="external_process", base_url="acp+tcp://127.0.0.1:9",
                          process_command="not-installed-anywhere")
    monkeypatch.setitem(providers._REGISTRY, tcp.name, tcp)
    monkeypatch.setitem(auth.PROVIDER_REGISTRY, tcp.name, auth.ProviderConfig(
        tcp.name, "Remote ACP", tcp.auth_type, inference_base_url=tcp.base_url))
    tcp_row = {"slug": tcp.name, "models": ["remote-model"]}
    _apply_picker_hints([tcp_row])
    assert tcp_row["authenticated"] is True and "warning" not in tcp_row
