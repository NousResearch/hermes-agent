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


def _shown(dashboard):
    r = dashboard.get("/api/config")
    assert r.status_code == 200, r.text
    return r.json()


# Every name key a section reads, and a vendor for each.
VENDORS = {
    "tts": {"provider": "edge", "backend": "elevenlabs", "cloud_provider": "openai"},
    "stt": {"provider": "groq", "backend": "local", "cloud_provider": "openai"},
    "image_gen": {"provider": "fal", "backend": "fal", "cloud_provider": "krea"},
    "video_gen": {"provider": "fal", "backend": "fal", "cloud_provider": "kling"},
}
STORED = [
    pytest.param(section, {**flag, **{key: vendors[key] for key in keys}}, id=f"{section}-{flag}-{keys}")
    for section, vendors in VENDORS.items()
    for flag in ({}, {"use_gateway": True}, {"use_gateway": "yes"}, {"use_gateway": False})
    for keys in ((), ("provider",), ("backend",), ("cloud_provider",), ("provider", "backend"),
                 ("provider", "cloud_provider"))
]


class TestSettingsKeepsWhatIsStored:
    @pytest.mark.parametrize("section, stored", STORED)
    def test_reading_and_saving_back_changes_nothing(self, home, dashboard, section, stored):
        _write(home, {"model": {"default": "m"}, **({section: stored} if stored else {})})
        _save(dashboard, {})  # what any save adds to a file (its version) is not this section's
        before, picked = _read(home), read_selection(section)
        shown = _shown(dashboard)
        assert {k: shown.get(section, {}).get(k) for k in stored} == stored
        _save(dashboard, shown)
        assert (_read(home), read_selection(section)) == (before, picked)

    def test_an_expanded_name_sent_back_is_no_pick(self, home, dashboard, monkeypatch):
        monkeypatch.setenv("SPEECH_ENGINE", "edge")
        _write(home, {"tts": {"use_gateway": True, "provider": "${SPEECH_ENGINE}"}})
        _save(dashboard, _shown(dashboard))
        assert read_selection("tts") == "nous"

    @pytest.mark.parametrize("sent", [{"provider": "edge"}, {"use_gateway": False}])
    def test_picking_the_engine_the_file_already_names_runs_it(self, home, dashboard, sent):
        # The reported file: the flag beside the engine the user wants. Desktop sends what changed.
        _write(home, {"tts": {"use_gateway": True, "provider": "edge"}})
        _save(dashboard, {"tts": sent})
        assert _read(home)["tts"] == {"provider": "edge"}
        assert _get_provider(_read(home)["tts"]) == "edge"

    def test_the_dashboard_offers_the_engine_it_shows(self, home, dashboard):
        _write(home, {"tts": {"use_gateway": True, "provider": "edge"}, "stt": {"use_gateway": True, "provider": "local"}})
        fields = dashboard.get("/api/config/schema").json()["fields"]
        for section in ("tts", "stt"):
            assert _shown(dashboard)[section]["provider"] in fields[f"{section}.provider"]["options"]

    def test_the_tools_picker_marks_the_engine_that_runs(self, home):
        from hermes_cli.tools_config_providers import _is_provider_active

        config = {"tts": {"use_gateway": True, "provider": "edge"}, "stt": {"use_gateway": True, "provider": "groq"}}
        assert not _is_provider_active({"name": "Microsoft Edge TTS", "tts_provider": "edge"}, config)
        # The transcriber reads stt.provider and never the flag.
        assert _is_provider_active({"name": "Groq", "stt_provider": "groq"}, config)


def _pick_in_setup(dashboard, monkeypatch, engine):
    from types import SimpleNamespace
    from hermes_cli import nous_subscription, setup_tts
    from hermes_cli.config import load_config

    label = {"edge": "Edge TTS", "nous": "Nous Subscription"}[engine]
    monkeypatch.setattr(setup_tts.tool_backend_helpers, "managed_nous_tools_enabled", lambda **_: True)
    monkeypatch.setattr(nous_subscription, "get_nous_subscription_features",
                        lambda *_a, **_k: SimpleNamespace(nous_auth_present=True))
    monkeypatch.setattr(setup_tts._setup, "prompt_choice", lambda question, choices, default=0, **_: next(
        i for i, c in enumerate(choices) if c.startswith(label)) if "provider" in question else default)
    setup_tts._setup_tts_provider(load_config())


def _pick_in_settings(dashboard, monkeypatch, engine):
    _save(dashboard, {"tts": {"provider": engine}})


def _pick_in_tools(dashboard, monkeypatch, engine):
    from hermes_cli.config import load_config, save_config
    from hermes_cli.tools_config import TOOL_CATEGORIES
    from hermes_cli.tools_config_providers import _write_provider_config

    rows = TOOL_CATEGORIES["tts"]["providers"]
    row = next(r for r in rows if (r.get("managed_nous_feature") if engine == "nous" else r["tts_provider"] == engine))
    config = load_config()
    _write_provider_config(row, config, managed_feature=row.get("managed_nous_feature"))
    save_config(config)


def _pick_with_config_set(dashboard, monkeypatch, engine):
    set_config_value("tts.provider", engine)


@pytest.mark.parametrize("pick", [_pick_in_setup, _pick_in_settings, _pick_in_tools, _pick_with_config_set])
@pytest.mark.parametrize("stored", [
    {"use_gateway": True, "provider": "openai"}, {"use_gateway": True, "provider": "edge"}, {"provider": "openai"}])
def test_edge_then_managed_again_ends_in_the_managed_route(home, dashboard, monkeypatch, pick, stored):
    from types import SimpleNamespace
    from speech.synthesis import openai_compatible

    monkeypatch.setenv("VOICE_TOOLS_OPENAI_KEY", "a-direct-key-must-not-win")
    monkeypatch.setattr(openai_compatible, "resolve_managed_tool_gateway",
                        lambda _: SimpleNamespace(nous_user_token="token", gateway_origin="https://gateway.test"))
    _write(home, {"tts": stored})
    pick(dashboard, monkeypatch, "edge")
    assert (_get_provider(_read(home)["tts"]), read_selection("tts")) == ("edge", "edge")
    pick(dashboard, monkeypatch, "nous")
    assert openai_compatible._resolve_openai_audio_client_config() == ("token", "https://gateway.test/v1", True)
