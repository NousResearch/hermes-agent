"""Every app window polls ``/api/status``; an unchanged config.yaml is parsed once, not twice per poll."""

from __future__ import annotations

import pytest

import utils.files
from hermes_constants import get_hermes_home


@pytest.fixture
def parses(monkeypatch):
    """The config.yaml documents parsed since the last clear (told apart by a marker key)."""
    seen: list[str] = []
    real = utils.files.yaml.safe_load

    def counted(stream):
        text = stream if isinstance(stream, (str, bytes)) else stream.read()
        if "poll_marker" in str(text):
            seen.append(str(text))
        return real(text)

    monkeypatch.setattr(utils.files.yaml, "safe_load", counted)
    return seen


def test_repeated_status_polls_parse_an_unchanged_config_once(parses, _isolate_hermes_home):
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    config = get_hermes_home() / "config.yaml"
    config.write_text("poll_marker: 1\n_config_version: 41\n", encoding="utf-8")
    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    assert client.get("/api/status").json()["config_version"] == 41
    parses.clear()

    assert client.get("/api/status").json()["config_version"] == 41
    assert parses == []

    # Same size, same timestamp tick: the next poll still reports it.
    config.write_text("poll_marker: 1\n_config_version: 42\n", encoding="utf-8")
    assert client.get("/api/status").json()["config_version"] == 42


def test_a_reader_of_the_yaml_layers_owns_what_it_gets(parses, _isolate_hermes_home, monkeypatch):
    from hermes_cli.config_layers import read_yaml_layers

    home = get_hermes_home()
    monkeypatch.setenv("POLL_TEST_VALUE", "one")
    # A byte-order mark, as Notepad writes it, reads as before.
    (home / "config.yaml").write_text(
        "poll_marker: 1\nplatforms:\n  demo: {extra: [a], note: '${POLL_TEST_VALUE}'}\n", encoding="utf-8-sig")
    first = read_yaml_layers(home)
    assert first["poll_marker"] == 1 and first["platforms"]["demo"]["note"] == "one"
    first["platforms"]["demo"]["extra"].append("changed by the caller")
    first["platforms"]["demo"]["note"] = "changed by the caller"
    parses.clear()
    monkeypatch.setenv("POLL_TEST_VALUE", "two")

    assert read_yaml_layers(home)["platforms"] == {"demo": {"extra": ["a"], "note": "two"}}
    assert parses == []
