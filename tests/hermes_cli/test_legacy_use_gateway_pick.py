"""A provider picked with ``hermes config set`` or saved through ``PUT /api/config`` (Desktop's
Settings, the web dashboard) drops the section's legacy ``use_gateway: true``, as the ``hermes
tools`` picker does (#171208). A true flag reads as the managed Nous pick whatever the section's
name key says (``read_selection``, ``tts_tool._get_provider``), so a pick saved next to it never
ran: Settings showed ``edge`` while speech still went through the gateway."""

import os
from unittest.mock import patch

import pytest
import hermes_yaml as yaml

import hermes_cli.config as config_mod
from hermes_cli.config import set_config_value
from tools.tool_backend_helpers import read_selection
from tools.tts_tool import _get_provider

# (section, name key, a vendor) for each section whose pick a true use_gateway overrides.
PICKS = [
    ("tts", "provider", "elevenlabs"),
    ("stt", "provider", "local"),
    ("image_gen", "provider", "fal"),
    ("video_gen", "provider", "fal"),
    ("browser", "cloud_provider", "browserbase"),
    ("web", "backend", "tavily"),
]


@pytest.fixture
def home(tmp_path):
    (tmp_path / ".env").touch()
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        yield tmp_path


@pytest.fixture
def dashboard(home, monkeypatch):
    from starlette.testclient import TestClient
    from tui_gateway import server
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    monkeypatch.setattr(server, "_hermes_home", home)
    server._cfg_cache = server._cfg_sig = server._cfg_path = None
    config_mod._LOAD_CONFIG_CACHE.clear()
    config_mod._RAW_CONFIG_CACHE.clear()
    client = TestClient(app, raise_server_exceptions=False)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    yield client
    server._cfg_cache = server._cfg_sig = server._cfg_path = None


def _write(home, config):
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def _read(home):
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))


def _save(dashboard, config):
    r = dashboard.put("/api/config", json={"config": config})
    assert r.status_code == 200, r.text


class TestConfigSet:
    @pytest.mark.parametrize("section, key, vendor", PICKS)
    def test_a_provider_pick_drops_the_legacy_flag(self, home, capsys, section, key, vendor):
        _write(home, {section: {"use_gateway": True}})
        set_config_value(f"{section}.{key}", vendor)
        assert _read(home)[section] == {key: vendor}
        assert read_selection(section) == vendor
        assert f"removed the legacy {section}.use_gateway" in capsys.readouterr().out

    def test_speech_then_uses_the_provider_set(self, home):
        _write(home, {"tts": {"use_gateway": True, "provider": "edge"}})
        set_config_value("tts.provider", "edge")
        assert _get_provider(_read(home)["tts"]) == "edge"

    @pytest.mark.parametrize("key, value", [
        ("tts.edge.voice", "en-US-AvaNeural"), ("tts.keep_warm_seconds", "120"), ("tts.provider", "")])
    def test_a_set_that_is_not_a_pick_keeps_the_flag(self, home, key, value):
        _write(home, {"tts": {"use_gateway": True}})
        set_config_value(key, value)
        assert _read(home)["tts"]["use_gateway"] is True
        assert read_selection("tts") == "nous"


class TestDashboardSave:
    @pytest.mark.parametrize("section, key, vendor", PICKS)
    def test_a_provider_pick_drops_the_flag(self, home, dashboard, section, key, vendor):
        # Desktop sends what changed; the flag is still in the file the save merges over.
        _write(home, {section: {"use_gateway": True}})
        _save(dashboard, {section: {key: vendor}})
        assert _read(home)[section] == {key: vendor}
        assert read_selection(section) == vendor

    def test_speech_then_uses_the_provider_picked(self, home, dashboard):
        # The web dashboard sends the whole record it read, the flag included.
        _write(home, {"tts": {"use_gateway": True, "provider": "openai"}})
        _save(dashboard, {"tts": {"use_gateway": True, "provider": "edge", "edge": {"voice": "en-US-AvaNeural"}}})
        assert _get_provider(_read(home)["tts"]) == "edge"

    @pytest.mark.parametrize("sent", ["openai", "OpenAI ", ""])
    def test_a_save_that_picks_nothing_new_keeps_the_flag(self, home, dashboard, sent):
        # A whole-record save re-sends the flag with the pick: the route must not change under it.
        _write(home, {"tts": {"use_gateway": True, "provider": "openai"}})
        _save(dashboard, {"tts": {"use_gateway": True, "provider": sent, "openai": {"voice": "nova"}}})
        assert _read(home)["tts"]["use_gateway"] is True
        assert read_selection("tts") == "nous"

    @pytest.mark.parametrize("stored, shown", [({}, "edge"), ({"provider": None}, None)])
    def test_a_save_that_echoes_what_the_form_showed_keeps_the_flag(self, home, dashboard, stored, shown):
        # The form shows the stored provider, else the default (tts.provider: edge), and a
        # whole-record save sends it back: that is not a pick.
        _write(home, {"tts": {"use_gateway": True, **stored}})
        _save(dashboard, {"tts": {"use_gateway": True, "provider": shown}})
        assert _read(home)["tts"]["use_gateway"] is True
