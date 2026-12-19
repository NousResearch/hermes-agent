"""The MoA preset editors round-trip ``triage``, ``reference_deadline`` and slot ``description``.

The Desktop and dashboard editors GET ``/api/model/moa``, edit, and PUT the whole map back. A
field the payload model does not declare is stripped from the body, and the normalized preset then
writes ``null`` over the stored value: one editor save erased ``reference_deadline`` and every
advisor description, and an editor could neither show nor clear triage. Real HTTP path against a
temp HERMES_HOME.
"""

from __future__ import annotations

import pytest

_TRIAGE = {"provider": "openrouter", "model": "google/gemini-3-flash", "reasoning_effort": "low", "timeout": 12}


def _seed(home, monkeypatch, preset_extra: dict) -> None:
    from ruamel.yaml import YAML

    monkeypatch.setenv("HERMES_HOME", str(home))
    preset = {
        "reference_models": [
            {"provider": "openai-codex", "model": "gpt-5.5", "description": "careful code review"},
            {"provider": "openrouter", "model": "deepseek/deepseek-v4-pro"},
        ],
        "aggregator": {"provider": "anthropic", "model": "claude-opus-5"},
        **preset_extra,
    }
    with (home / "config.yaml").open("w", encoding="utf-8") as fh:
        YAML(typ="rt").dump({"moa": {"default_preset": "review", "presets": {"review": preset}}}, fh)


@pytest.fixture
def client():
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    test_client = TestClient(app)
    test_client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return test_client


def _stored_preset() -> dict:
    from hermes_cli.config import read_raw_config

    return read_raw_config()["moa"]["presets"]["review"]


def test_get_put_round_trip_keeps_triage_deadline_and_descriptions(tmp_path, monkeypatch, client):
    _seed(tmp_path, monkeypatch, {"triage": dict(_TRIAGE), "reference_deadline": 45})

    current = client.get("/api/model/moa")
    assert current.status_code == 200, current.text
    body = current.json()
    body["presets"]["review"]["enabled"] = False  # an unrelated edit in the editor

    saved = client.put("/api/model/moa", json=body)
    assert saved.status_code == 200, saved.text

    preset = _stored_preset()
    assert preset["enabled"] is False
    assert preset["reference_deadline"] == 45
    assert preset["triage"] == {**_TRIAGE, "timeout": 12.0}
    assert preset["reference_models"][0]["description"] == "careful code review"
    assert saved.json()["presets"]["review"]["triage"]["model"] == "google/gemini-3-flash"


def test_editor_sets_and_clears_the_pyramid_fields(tmp_path, monkeypatch, client):
    _seed(tmp_path, monkeypatch, {})
    body = client.get("/api/model/moa").json()
    preset = body["presets"]["review"]
    preset["triage"] = {"provider": "openrouter", "model": "google/gemini-3-flash", "timeout": 8}
    preset["reference_deadline"] = 30
    preset["reference_models"][1]["description"] = "long-context reading"

    assert client.put("/api/model/moa", json=body).status_code == 200
    stored = _stored_preset()
    assert stored["triage"]["timeout"] == 8.0
    assert stored["reference_deadline"] == 30.0
    assert stored["reference_models"][1]["description"] == "long-context reading"

    # Explicit nulls from a current editor switch both layers off again.
    preset["triage"] = None
    preset["reference_deadline"] = None
    assert client.put("/api/model/moa", json=body).status_code == 200
    stored = _stored_preset()
    assert stored.get("triage") is None
    assert stored.get("reference_deadline") is None


def test_older_client_that_omits_the_keys_keeps_the_stored_layers(tmp_path, monkeypatch, client):
    """An editor built before these fields existed sends no ``triage`` / ``reference_deadline`` key."""
    _seed(tmp_path, monkeypatch, {"triage": dict(_TRIAGE), "reference_deadline": 45})
    body = client.get("/api/model/moa").json()
    for key in ("triage", "reference_deadline"):
        body["presets"]["review"].pop(key)

    assert client.put("/api/model/moa", json=body).status_code == 200
    stored = _stored_preset()
    assert stored["triage"]["model"] == "google/gemini-3-flash"
    assert stored["reference_deadline"] == 45


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("triage", {"provider": "openrouter", "model": ""}),
        ("triage", {"provider": "openrouter", "model": "google/gemini-3-flash", "timeout": 0}),
        ("triage", {"provider": "openrouter", "model": "google/gemini-3-flash", "timeout": True}),
        ("reference_deadline", -5),
        ("reference_deadline", True),
    ],
)
def test_invalid_pyramid_fields_are_refused_without_writing(tmp_path, monkeypatch, client, field, value):
    _seed(tmp_path, monkeypatch, {})
    before = (tmp_path / "config.yaml").read_text(encoding="utf-8")
    body = client.get("/api/model/moa").json()
    body["presets"]["review"][field] = value

    response = client.put("/api/model/moa", json=body)

    assert response.status_code == 422, response.text
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == before


def test_disabled_triage_with_a_blank_slot_is_accepted(tmp_path, monkeypatch, client):
    """``validate_moa_payload`` allows a switched-off triage block to be incomplete."""
    _seed(tmp_path, monkeypatch, {})
    body = client.get("/api/model/moa").json()
    body["presets"]["review"]["triage"] = {"provider": "", "model": "", "enabled": False}

    assert client.put("/api/model/moa", json=body).status_code == 200
    assert _stored_preset().get("triage") is None


def test_a_save_without_triage_writes_no_triage_key(tmp_path, monkeypatch, client):
    """No preset gains a ``triage: null`` line in config.yaml just because an editor saved it."""
    _seed(tmp_path, monkeypatch, {})
    body = client.get("/api/model/moa").json()
    body["presets"]["review"]["enabled"] = False

    assert client.put("/api/model/moa", json=body).status_code == 200
    assert "triage" not in _stored_preset()
    assert "triage" not in (tmp_path / "config.yaml").read_text(encoding="utf-8")
