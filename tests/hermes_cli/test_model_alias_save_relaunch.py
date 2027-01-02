"""A persisted alias pick relaunches on the credential its live session used.

``/model <alias> --global`` and the dashboard's main-slot save write the alias's route to
config.yaml. The live session authenticated the alias host with the alias's OWN key; the next
launch must resolve the same key — not another ``providers:`` entry registered at the same URL,
not no key at all for a local-label (ollama / vllm) alias, and not a case-variant alias's key.

Each case saves through the real surface (``POST /api/model/set`` / ``persist_model_selection``)
and then relaunches: a fresh interpreter loads the profile's ``.env`` and resolves the runtime the
way a new session does, so nothing from the saving process (alias cache, loaded env) leaks in.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ALIAS_HOST = "https://theta.example.test/v1"
OTHER_HOST = "https://other.example.test/v1"
ALIAS_SECRET = "sk-theta-ALIAS-OWN"
RIVAL_SECRET = "sk-rival-OTHER-ACCOUNT"
REPO_ROOT = Path(__file__).resolve().parents[2]

RELAUNCH = """
import json
from hermes_cli.env_loader import load_hermes_dotenv
load_hermes_dotenv()
from hermes_cli.runtime_provider import resolve_runtime_provider
rt = resolve_runtime_provider()
print(json.dumps({"base_url": rt.get("base_url"), "api_key": rt.get("api_key")}, default=repr))  # key_cmd: a token source
"""


def _write_profile(config_yaml: str) -> Path:
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(config_yaml, encoding="utf-8")
    (home / ".env").write_text(f"THETA_API_KEY={ALIAS_SECRET}\nRIVAL_KEY={RIVAL_SECRET}\n", encoding="utf-8")
    return home


def _accept_every_model(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.models_validate.validate_requested_model",
        lambda *a, **k: {"accepted": True, "persist": True, "recognized": True, "message": ""})


def _relaunch(home: Path) -> tuple[str, str]:
    """``(base_url, api_key)`` a brand-new process resolves from *home*'s saved config."""
    env = {k: v for k, v in os.environ.items() if k not in {"THETA_API_KEY", "RIVAL_KEY"}}
    env.update(HERMES_HOME=str(home), PYTHONPATH=os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")])))
    out = subprocess.run([sys.executable, "-c", RELAUNCH], cwd=REPO_ROOT, env=env, capture_output=True, text=True,
                         timeout=120, check=True)
    rt = json.loads(out.stdout.strip().splitlines()[-1])
    return rt["base_url"], rt["api_key"]


def _live_alias_pick(monkeypatch, explicit_provider: str = ""):
    """``/model theta [--provider X] --global`` in-process, as the CLI calls it."""
    from hermes_cli.config import get_compatible_custom_providers, load_config
    from hermes_cli.env_loader import load_hermes_dotenv
    import hermes_cli.model_switch as ms

    load_hermes_dotenv()
    _accept_every_model(monkeypatch)
    monkeypatch.setattr(ms, "DIRECT_ALIASES", {})
    cfg = load_config()
    result = ms.switch_model(
        raw_input="theta", explicit_provider=explicit_provider, current_provider="custom",
        current_model="other-1", current_base_url=OTHER_HOST, current_api_key="", is_global=True,
        user_providers=cfg.get("providers") or {}, custom_providers=get_compatible_custom_providers(cfg))
    assert result.success, result.error_message
    assert (result.base_url, result.api_key) == (ALIAS_HOST, ALIAS_SECRET)  # the live session's credential
    return result


def _same_endpoint_rival(entry_name: str) -> str:
    return (
        "model:\n  default: other-1\n  provider: custom\n"
        f"  base_url: {OTHER_HOST}\n"
        f"providers:\n  {entry_name}:\n    base_url: {ALIAS_HOST}\n    key_env: RIVAL_KEY\n"
        "model_aliases:\n  theta:\n    model: theta-1\n    provider: custom\n"
        f"    base_url: {ALIAS_HOST}\n    key_env: THETA_API_KEY\n")


class TestDashboardSaveThenRelaunch:
    def _save_alias_pick(self, monkeypatch, entry_name: str) -> Path:
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient

        home = _write_profile(_same_endpoint_rival(entry_name))
        _live_alias_pick(monkeypatch, explicit_provider="custom")
        from hermes_cli import web_server

        with TestClient(web_server.app, raise_server_exceptions=False) as client:
            client.headers["Authorization"] = f"Bearer {web_server._SESSION_TOKEN}"
            resp = client.post("/api/model/set", json={
                "scope": "main", "provider": "custom", "model": "theta", "confirm_expensive_model": True})
        assert resp.status_code == 200 and resp.json()["ok"], resp.text
        saved = (home / "config.yaml").read_text(encoding="utf-8")
        assert ALIAS_SECRET not in saved and RIVAL_SECRET not in saved
        return home

    def test_another_entry_at_the_alias_endpoint_does_not_take_the_saved_route(self, monkeypatch):
        home = self._save_alias_pick(monkeypatch, "acct-b")
        assert _relaunch(home) == (ALIAS_HOST, ALIAS_SECRET)

    def test_a_same_endpoint_custom_block_does_not_overwrite_the_alias_pointer(self, monkeypatch):
        from hermes_cli.config import read_user_config_raw

        model = read_user_config_raw(self._save_alias_pick(monkeypatch, "custom") / "config.yaml")["model"]
        assert {k: model[k] for k in ("api_key", "key_env") if k in model} == {"key_env": "THETA_API_KEY"}


class TestGlobalPickThenRelaunch:
    @pytest.mark.parametrize("entry_url", [ALIAS_HOST, OTHER_HOST])
    @pytest.mark.parametrize("credential", ["key_env: THETA_API_KEY", "api_key: ${THETA_API_KEY}"])
    def test_alias_naming_a_configured_provider_keeps_its_own_key(self, monkeypatch, entry_url, credential):
        import hermes_cli.model_switch as ms

        home = _write_profile(
            f"model:\n  default: other-1\n  provider: custom\n  base_url: {OTHER_HOST}\n"
            f"providers:\n  acct-b:\n    base_url: {entry_url}\n    key_env: RIVAL_KEY\n"
            "model_aliases:\n  theta:\n    model: theta-1\n    provider: acct-b\n"
            f"    base_url: {ALIAS_HOST}\n    {credential}\n")
        result = _live_alias_pick(monkeypatch)
        ms.persist_model_selection(result)
        assert _relaunch(home) == (result.base_url, result.api_key)
        assert ALIAS_SECRET not in (home / "config.yaml").read_text(encoding="utf-8")

    @pytest.mark.parametrize("credential", ["key_env: THETA_API_KEY", "api_key: ${THETA_API_KEY}"])
    def test_matching_named_route_stays_selected_beside_custom(self, monkeypatch, credential):
        import hermes_cli.model_switch as ms
        from hermes_cli.config import read_user_config_raw

        monkeypatch.setenv("ENTRY_URL", ALIAS_HOST)
        home = _write_profile(
            f"model:\n  default: other-1\n  provider: custom\n  base_url: {OTHER_HOST}\n"
            f"providers:\n  custom:\n    base_url: {OTHER_HOST}\n    key_env: RIVAL_KEY\n"
            f"  acct-b:\n    base_url: ${{ENTRY_URL}}/\n    {credential}\n"
            "model_aliases:\n  theta:\n    model: theta-1\n    provider: acct-b\n"
            f"    base_url: {ALIAS_HOST}\n    {credential}\n")
        ms.persist_model_selection(_live_alias_pick(monkeypatch))
        assert _relaunch(home) == (ALIAS_HOST, ALIAS_SECRET)
        saved = read_user_config_raw(home / "config.yaml")["model"]
        assert saved["provider"] == "acct-b"
        assert not {"key_env", "api_key"}.intersection(saved)

    def test_named_entry_with_a_key_command_does_not_take_the_alias(self, monkeypatch, tmp_path):
        import hermes_cli.model_switch as ms

        helper = tmp_path / "mint_key.py"
        helper.write_text(f"print({RIVAL_SECRET!r})\n", encoding="utf-8")
        home = _write_profile(
            f"model:\n  default: other-1\n  provider: custom\n  base_url: {OTHER_HOST}\n"
            f"providers:\n  acct-b:\n    base_url: {ALIAS_HOST}\n    key_env: THETA_API_KEY\n"
            f"    key_cmd: '\"{sys.executable}\" \"{helper}\"'\n"
            "model_aliases:\n  theta:\n    model: theta-1\n    provider: acct-b\n"
            f"    base_url: {ALIAS_HOST}\n    key_env: THETA_API_KEY\n")
        ms.persist_model_selection(_live_alias_pick(monkeypatch))
        assert _relaunch(home) == (ALIAS_HOST, ALIAS_SECRET)

    @pytest.mark.parametrize("legacy", [False, True])
    @pytest.mark.parametrize("address, key_env", [("baseUrl", "THETA_API_KEY"), ("base_url", " THETA_API_KEY ")])
    def test_equivalent_named_entry_keeps_its_route_beside_custom(self, monkeypatch, legacy, address, key_env):
        import hermes_cli.model_switch as ms

        entry = "custom_providers:\n  - name: acct-b" if legacy else "  acct-b:"
        home = _write_profile(
            f"model:\n  default: other-1\n  provider: custom\n  base_url: {OTHER_HOST}\n"
            f"providers:\n  custom:\n    base_url: {OTHER_HOST}\n    key_env: RIVAL_KEY\n"
            f"{entry}\n    {address}: {ALIAS_HOST}\n    key_env: '{key_env}'\n"
            "model_aliases:\n  theta:\n    model: theta-1\n    provider: acct-b\n"
            f"    base_url: {ALIAS_HOST}\n    key_env: THETA_API_KEY\n")
        ms.persist_model_selection(_live_alias_pick(monkeypatch))
        assert _relaunch(home) == (ALIAS_HOST, ALIAS_SECRET)

    def test_legacy_entry_with_same_key_but_another_url_does_not_take_the_alias(self, monkeypatch):
        import hermes_cli.model_switch as ms

        home = _write_profile(
            f"model:\n  default: other-1\n  provider: custom\n  base_url: {OTHER_HOST}\n"
            f"custom_providers:\n  - name: acct-b\n    base_url: {OTHER_HOST}\n    key_env: THETA_API_KEY\n"
            "model_aliases:\n  theta:\n    model: theta-1\n    provider: acct-b\n"
            f"    base_url: {ALIAS_HOST}\n    key_env: THETA_API_KEY\n")
        ms.persist_model_selection(_live_alias_pick(monkeypatch))
        assert _relaunch(home) == (ALIAS_HOST, ALIAS_SECRET)

    def test_cli_alias_pick_beside_a_same_endpoint_entry(self, monkeypatch):
        import hermes_cli.model_switch as ms

        home = _write_profile(_same_endpoint_rival("acct-b"))
        ms.persist_model_selection(_live_alias_pick(monkeypatch, explicit_provider="custom"))
        assert _relaunch(home) == (ALIAS_HOST, ALIAS_SECRET)

    @pytest.mark.parametrize("label", ["ollama", "vllm"])
    @pytest.mark.parametrize("credential", ["key_env: THETA_API_KEY", "api_key: ${THETA_API_KEY}"])
    def test_local_label_alias_keeps_its_key_pointer(self, monkeypatch, label, credential):
        import hermes_cli.model_switch as ms

        home = _write_profile(
            f"model:\n  default: other-1\n  provider: custom\n  base_url: {OTHER_HOST}\n"
            f"model_aliases:\n  theta:\n    model: theta-1\n    provider: {label}\n"
            f"    base_url: {ALIAS_HOST}\n    {credential}\n")
        ms.persist_model_selection(_live_alias_pick(monkeypatch))
        assert ALIAS_SECRET not in (home / "config.yaml").read_text(encoding="utf-8")
        assert _relaunch(home) == (ALIAS_HOST, ALIAS_SECRET)

    @pytest.mark.parametrize("section", ["model_aliases", "model.aliases"])
    def test_case_colliding_aliases_persist_the_one_the_session_used(self, monkeypatch, section):
        import hermes_cli.model_switch as ms

        def entry(name: str, key_env: str) -> str:
            pad = "    " if section == "model.aliases" else "  "
            return (f"{pad}{name}:\n{pad}  model: theta-1\n{pad}  provider: custom\n"
                    f"{pad}  base_url: {ALIAS_HOST}\n{pad}  key_env: {key_env}\n")

        # model_aliases: the last spelling wins the live lookup; model.aliases: the first does.
        first, second = ("RIVAL_KEY", "THETA_API_KEY") if section == "model_aliases" else ("THETA_API_KEY", "RIVAL_KEY")
        header = "model_aliases:\n" if section == "model_aliases" else "  aliases:\n"
        aliases = header + entry("Theta", first) + entry("theta", second)
        model = f"model:\n  default: other-1\n  provider: custom\n  base_url: {OTHER_HOST}\n"
        home = _write_profile(model + aliases)
        ms.persist_model_selection(_live_alias_pick(monkeypatch))
        assert _relaunch(home) == (ALIAS_HOST, ALIAS_SECRET)
