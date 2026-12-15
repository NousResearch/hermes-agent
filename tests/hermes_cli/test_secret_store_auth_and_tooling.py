"""Auth record ownership, cache stamps and file-only operations."""

import copy
import json
import pickle

import pytest

from hermes_cli import auth, config_backend, profile_provision, profiles_run_elsewhere
from hermes_scope import BoundSecrets
from tests.hermes_secret_port.test_secret_store_routing import memory as memory  # noqa: PLC0414 -- shared pytest fixture


def test_auth_changes_are_per_record_and_bootstrap_is_local(tmp_path, memory):
    path = tmp_path / "auth.json"
    path.write_text(json.dumps({"providers": {"bootstrap": {"id": 1}, "stale": {}}}))
    memory.write_view(tmp_path, auth={"other": {"id": 2}, "pool:x": {"entries": [{"id": 1}]}})
    image = auth._load_auth_store(path)
    assert set(image["providers"]) == {"bootstrap", "other"}
    memory.write_view(tmp_path, auth={"other": {"id": 3}, "concurrent": {}})
    image["providers"]["bootstrap"]["id"] = 4
    image["credential_pool"]["x"][0]["id"] = 5
    image["active_provider"] = "other"
    auth._save_auth_store(image, path)
    assert memory.writes[-1] == (tmp_path, {"pool:x": {"entries": [{"id": 5}]},
                                          "hermes:store": {"active_provider": "other"}})
    local = json.loads(path.read_text())
    assert local["providers"] == {"bootstrap": {"id": 4}}
    assert "credential_pool" not in local and "active_provider" not in local
    del image["credential_pool"]["x"]
    auth._save_auth_store(image, path)
    assert memory.writes[-1][1] == {"pool:x": None}
    assert auth._load_auth_store(path)["providers"]["other"] == {"id": 3}


@pytest.mark.parametrize("elsewhere", [True, False])
def test_changed_route_never_writes_either_side(tmp_path, memory, monkeypatch, elsewhere):
    from hermes_secret_port.routing import AuthRouteChanged
    path = tmp_path / "auth.json"
    monkeypatch.setattr(profiles_run_elsewhere, "home_runs_elsewhere", lambda home: elsewhere)
    image = auth._load_auth_store(path)
    image["providers"]["added"] = {"id": 1}
    elsewhere = not elsewhere
    with pytest.raises(AuthRouteChanged):
        auth._save_auth_store(image, path)
    assert not path.exists() and not memory.writes


def test_global_memo_tracks_store_and_local_file_independently(tmp_path, memory, monkeypatch):
    path = tmp_path / "auth.json"
    monkeypatch.setattr(auth, "_global_auth_file_path", lambda: path)
    monkeypatch.setattr(auth, "_global_auth_store_cache", None)
    memory.write_view(tmp_path, auth={"remote": {"id": 1}})
    first = auth._load_global_auth_store()
    assert first["providers"]["remote"]["id"] == 1
    assert auth._load_global_auth_store() is first
    memory.write_view(tmp_path, auth={"remote": {"id": 2}})
    assert auth._load_global_auth_store()["providers"]["remote"]["id"] == 2
    for ident in (1, 234):
        path.write_text(json.dumps({"providers": {"bootstrap": {"id": ident}}}))
        assert auth._load_global_auth_store()["providers"]["bootstrap"] == {"id": ident}


def test_direct_readers_and_photon_round_trip(tmp_path, memory, monkeypatch):
    from hermes_cli.auth_xai import has_xai_credentials
    from plugins.platforms.photon import auth as photon
    from plugins.web.openai_native.provider import has_codex_credentials
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    assert not has_xai_credentials() and not has_codex_credentials()
    tokens = {"tokens": {"access_token": "fixture"}}
    memory.write_view(tmp_path, auth={"xai-oauth": tokens, "openai-codex": tokens})
    assert has_xai_credentials() and has_codex_credentials()
    photon.store_photon_token("fixture")
    assert photon.load_photon_token() == "fixture"
    assert "fixture" not in (tmp_path / "auth.json").read_text()
    photon.clear_photon_token()
    assert photon.load_photon_token() is None
    assert has_codex_credentials()


def test_clone_refusal_replies_4062_and_exits_cleanly(tmp_path, memory, monkeypatch, capsys):
    from pathlib import Path
    from types import SimpleNamespace
    from hermes_cli import profile_cmd, profile_provision_gateway
    from tui_gateway import server
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr(profile_provision_gateway, "create_through_gateway", lambda request: None)
    reply = server._methods["profiles.create"](1, {"name": "copy", "clone_all": True, "no_alias": True})
    assert reply["error"]["code"] == 4062 and "memory" in reply["error"]["message"]
    assert isinstance(profile_provision.refusal_from(reply["error"]["data"]), ValueError)
    with pytest.raises(SystemExit) as exc:
        profile_cmd._profile_create(SimpleNamespace(profile_name="copy", clone_all=True, no_alias=True))
    assert exc.value.code == 1 and "memory" in "".join(capsys.readouterr())
    assert not (tmp_path / ".hermes/profiles/copy").exists()


def test_codex_catalog_ignores_unrelated_store_writes(tmp_path, memory, monkeypatch):
    from hermes_cli import codex_models, models
    monkeypatch.setattr(codex_models, "codex_catalog_credential_identity", lambda: "account-a/route")
    before = models._credential_fingerprint("openai-codex")
    memory.write_view(tmp_path, env_set={"TEST_STORE_KEY": "changed"})
    assert models._credential_fingerprint("openai-codex") == before
    monkeypatch.setattr(codex_models, "codex_catalog_credential_identity", lambda: "account-b/route")
    assert models._credential_fingerprint("openai-codex") != before


@pytest.mark.parametrize("token", ["ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"])
def test_anthropic_catalog_tracks_token_alongside_api_key(tmp_path, memory, token):
    from hermes_cli import models
    memory.write_view(tmp_path, env_set={"ANTHROPIC_API_KEY": "canonical", token: "first"})
    before = models._credential_fingerprint("anthropic")
    memory.write_view(tmp_path, env_set={token: "second"})
    assert models._credential_fingerprint("anthropic") != before


def test_catalog_tracks_named_store_key_before_canonical_key(tmp_path, memory):
    from hermes_cli import models
    (tmp_path / "config.yaml").write_text("model:\n  provider: deepseek\n  key_env: TEST_STORE_KEY\n")
    memory.write_view(tmp_path, env_set={"DEEPSEEK_API_KEY": "canonical", "TEST_STORE_KEY": "first"})
    assert auth.resolve_api_key_provider_credentials("deepseek")["source"] == "TEST_STORE_KEY"
    before = models._credential_fingerprint("deepseek")
    memory.write_view(tmp_path, env_set={"TEST_STORE_KEY": "second"})
    rotated = models._credential_fingerprint("deepseek")
    assert rotated != before
    memory.write_view(tmp_path, env_set={"DEEPSEEK_API_KEY": "unused"})
    assert models._credential_fingerprint("deepseek") == rotated
    memory.write_view(tmp_path, env_unset=("TEST_STORE_KEY",))
    assert models._credential_fingerprint("deepseek") != rotated


def test_catalog_with_direct_key_tracks_that_key_not_the_store(tmp_path, memory, monkeypatch):
    from hermes_cli import models
    monkeypatch.setenv("DEEPSEEK_API_KEY", "first")
    before = models._credential_fingerprint("deepseek")
    memory.write_view(tmp_path, env_set={"TEST_STORE_KEY": "changed"})
    assert models._credential_fingerprint("deepseek") == before
    monkeypatch.setenv("DEEPSEEK_API_KEY", "second")
    assert models._credential_fingerprint("deepseek") != before


def test_file_only_tools_refuse_but_voice_is_preserved(tmp_path, memory, monkeypatch):
    from hermes_secret_port.routing import SecretStoreUnavailable
    with pytest.raises(SecretStoreUnavailable, match="memory"):
        config_backend.require_profile_file_tooling("Backup")
    mirrored = {}
    monkeypatch.setattr(profile_provision, "_mirror_voice_sections", lambda path: True)
    with pytest.raises(profile_provision.CredentialMirrorRefused):
        profile_provision.mirror_launch_credentials(tmp_path, mirrored)
    assert mirrored == {"env": False, "auth": False, "voice": True}


def test_doctor_reports_store_not_missing_file(tmp_path, memory, monkeypatch):
    from hermes_cli import doctor, doctor_config
    monkeypatch.setattr(doctor, "HERMES_HOME", tmp_path)
    messages = []
    monkeypatch.setattr(doctor_config, "check_ok", lambda text, *args: messages.append(text))
    monkeypatch.setattr(memory, "doctor_warnings", lambda home: (("warning", "hint", "issue"),))
    findings = doctor_config._check_env_file(True)
    assert any("memory" in message for message in messages)
    assert "issue" in findings.issues and not (tmp_path / ".env").exists()


def test_bound_secrets_round_trip_without_printing_values():
    bound = BoundSecrets({"SAMPLE": "private-fixture"}, "home")
    assert copy.copy(bound) == pickle.loads(pickle.dumps(bound)) == bound  # noqa: S301 -- local fixture only
    assert "private-fixture" not in repr(bound)
