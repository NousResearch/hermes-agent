"""#145466: the Local / custom endpoint wizard posts ``provider: custom`` + a NEW ``base_url`` to
POST /api/model/set. With a named custom provider already configured, the legacy bare-``custom``
recovery bound the request to that provider: the response said ok, but its old URL stayed the
route and the new endpoint was never saved."""

import importlib
import json

import pytest

OLD_URL = "http://127.0.0.1:9/old/v1"
NEW_URL = "http://127.0.0.1:9/new/v1"

LAYOUTS = {
    "custom_providers_list": {
        "custom_providers": [{"name": "provider-a", "base_url": OLD_URL, "api_key": "key-a", "model": "model-a"}],
    },
    "providers_dict": {
        "providers": {"custom:provider-a": {"name": "provider-a", "base_url": OLD_URL, "api_key": "key-a",
                                            "default_model": "model-a"}},
    },
}


@pytest.fixture()
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    import hermes_cli.config as config_mod

    importlib.reload(config_mod)
    yield home
    importlib.reload(config_mod)


def _write(home, layout):
    cfg = {"model": {"provider": "custom:provider-a", "default": "model-a"}, **LAYOUTS[layout]}
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")


def _read(home):
    """The config as the runtime sees it: ``${VAR}`` references expanded (submitted keys live in
    .env, #77471)."""
    from hermes_cli.config import load_config

    return load_config()


def _endpoint_urls(cfg):
    rows = list(cfg.get("custom_providers") or []) + list((cfg.get("providers") or {}).values())
    return {str(r.get("base_url") or "") for r in rows if isinstance(r, dict)}


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("api_key", ["key-b", ""])
def test_wizard_save_with_new_url_routes_to_and_saves_the_new_endpoint(isolated_home, layout, api_key):
    from hermes_cli.web_server_config import _apply_model_assignment_sync

    _write(isolated_home, layout)
    result = _apply_model_assignment_sync("main", "custom", "model-b", "", NEW_URL, api_key)

    assert (result["provider"], result["base_url"]) == ("custom", NEW_URL)
    cfg = _read(isolated_home)
    model = cfg["model"]
    assert (model["provider"], model["default"], model["base_url"]) == ("custom", "model-b", NEW_URL)
    # The existing provider's credential never follows the request onto the new host.
    assert model.get("api_key", "") == api_key
    # Both endpoints are listed afterwards: the new one saved, the old one kept.
    assert {OLD_URL, NEW_URL} <= _endpoint_urls(cfg)


def test_bare_custom_without_url_still_recovers_the_named_provider(isolated_home):
    """Control: legacy configs whose stored provider is a bare ``custom`` keep self-healing onto
    the first named custom provider when no endpoint is submitted."""
    from hermes_cli.model_assignment import normalize_main_model_assignment
    from hermes_cli.web_server_config import _prepare_main_assignment

    _write(isolated_home, "custom_providers_list")
    assert normalize_main_model_assignment("custom", "model-a")[0] == "custom:provider-a"
    from hermes_cli.config import load_config

    _base_url, result = _prepare_main_assignment(load_config(), "custom", "model-a", "", "")
    assert (result.target_provider, result.base_url) == ("custom:provider-a", OLD_URL)


@pytest.mark.parametrize("api_key", ["key-b", ""])
def test_wizard_validation_probes_the_submitted_endpoint_not_the_saved_one(isolated_home, monkeypatch, api_key):
    """The active named provider's loopback URL sits in ``model.base_url``: validation must probe
    the submitted endpoint with the submitted key, never the saved route it is about to replace."""
    from hermes_cli import models_validate
    from hermes_cli.web_server_config import _apply_model_assignment_sync

    cfg = {"model": {"provider": "custom:provider-a", "default": "model-a", "base_url": OLD_URL,
                     "api_key": "key-a"}, **LAYOUTS["custom_providers_list"]}
    (isolated_home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    probes = []

    def record(model, provider, *, api_key=None, base_url=None, **_kw):
        probes.append((base_url, api_key))
        return {"accepted": True, "persist": True, "recognized": True, "message": ""}

    monkeypatch.setattr(models_validate, "validate_requested_model", record)
    _apply_model_assignment_sync("main", "custom", "model-b", "", NEW_URL, api_key)

    assert probes, "the submitted endpoint was never validated"
    assert all(url == NEW_URL for url, _ in probes), probes
    assert all((key or "") in {api_key, "no-key-required"} and key != "key-a" for _, key in probes), probes
    assert _read(isolated_home)["model"]["base_url"] == NEW_URL


COLLIDING_URL = "http://127.0.0.1:9/v1"
SUBMITTED_URL = "http://127.0.0.2:9/v1"


@pytest.mark.parametrize("api_key", ["key-b", ""])
def test_providers_custom_entry_never_lends_its_key_to_the_submitted_endpoint(isolated_home, monkeypatch, api_key):
    """A ``providers.custom`` entry shares its key with the bare selector the wizard submits. The
    submitted URL/key are the request's authority through validation AND persistence: the
    entry's host is never probed and its key is never written next to the new URL."""
    from hermes_cli import models_validate
    from hermes_cli.web_server_config import _apply_model_assignment_sync

    cfg = {"model": {"provider": "custom", "default": "model-a"},
           "providers": {"custom": {"base_url": COLLIDING_URL, "api_key": "key-a"}}}
    (isolated_home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    probes = []

    def record(model, provider, *, api_key=None, base_url=None, **_kw):
        probes.append((base_url, api_key))
        return {"accepted": True, "persist": True, "recognized": True, "message": ""}

    monkeypatch.setattr(models_validate, "validate_requested_model", record)
    result = _apply_model_assignment_sync("main", "custom", "model-b", "", SUBMITTED_URL, api_key)

    assert result["base_url"] == SUBMITTED_URL
    assert all(url == SUBMITTED_URL and key != "key-a" for url, key in probes), probes
    model = _read(isolated_home)["model"]
    assert (model["base_url"], model.get("api_key", "")) == (SUBMITTED_URL, api_key)


def test_bare_custom_without_url_still_selects_the_providers_custom_entry(isolated_home):
    """Control: with no submitted URL the ``providers.custom`` entry IS the selection, key included."""
    from hermes_cli.web_server_config import _apply_model_assignment_sync

    cfg = {"model": {"provider": "openrouter", "default": "model-a"},
           "providers": {"custom": {"base_url": COLLIDING_URL, "api_key": "key-a"}}}
    (isolated_home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    _apply_model_assignment_sync("main", "custom", "model-b", "", "", "")

    model = _read(isolated_home)["model"]
    assert (model["base_url"], model.get("api_key", "")) == (COLLIDING_URL, "key-a")


@pytest.mark.parametrize("url_key", ["api", "url", "base_url"])
def test_picking_a_providers_local_model_accepts_every_endpoint_spelling(isolated_home, monkeypatch, url_key):
    """#169928: the Desktop picker submits ``provider: local`` with the entry's own URL. A
    ``providers.local`` block may spell that URL ``api`` / ``url`` / ``base_url``; it names the same
    host either way, so it stays the selection instead of being dropped as another host's block."""
    from hermes_cli import models_validate
    from hermes_cli.web_server_config import _apply_model_assignment_sync

    cfg = {"model": {"provider": "openrouter", "default": "model-a"},
           "providers": {"local": {url_key: COLLIDING_URL, "transport": "chat_completions"}}}
    (isolated_home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(models_validate, "validate_requested_model",
                        lambda *_a, **_kw: {"accepted": True, "persist": True, "recognized": True, "message": ""})

    result = _apply_model_assignment_sync("main", "local", "model-b", "", COLLIDING_URL, "")

    assert result["base_url"] == COLLIDING_URL
    model = _read(isolated_home)["model"]
    assert (model["provider"], model["default"], model["base_url"]) == ("local", "model-b", COLLIDING_URL)


@pytest.mark.parametrize("url_key", ["api", "url", "base_url"])
def test_activating_a_custom_endpoint_accepts_every_endpoint_spelling(_isolate_hermes_home, url_key):
    """The dashboard's custom-endpoint list reads ``api`` / ``url`` / ``base_url``; its Use button
    activates the same entry instead of 400ing "custom endpoint is incomplete" on ``url``."""
    from starlette.testclient import TestClient

    from hermes_cli.config import load_config, save_config
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    cfg = load_config()
    cfg["providers"] = {"box": {"name": "Box", url_key: "https://llm.box.com/v1", "model": "m",
                                "models": {"m": {}}}}
    save_config(cfg)
    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    activated = client.post("/api/providers/custom-endpoints/box/activate", json={})

    assert activated.status_code == 200, activated.text
    model = load_config()["model"]
    assert (model["provider"], model["base_url"]) == ("box", "https://llm.box.com/v1")
