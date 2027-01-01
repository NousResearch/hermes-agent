"""A config no migration has reached runs TinyASR instead of the installer-seeded Whisper ``base``."""
import wave
from pathlib import Path
from types import SimpleNamespace as Namespace

import pytest

import hermes_yaml as yaml
from agent.runtime_scope import bind_profile_scope
from hermes_cli import profile_provision, setup, setup_quick, tools_config
from hermes_cli.cli_voice_mixin import CLIVoiceMixin
from hermes_cli.config import DEFAULT_CONFIG, load_config, migrate_config, save_config
from speech.transcription import transcriber
from speech.transcription.languages import needs_whisper

CURRENT = DEFAULT_CONFIG["_config_version"]
STAMPS = pytest.mark.parametrize("stamp", [{"_config_version": 59}, {}], ids=["stamped", "unstamped"])


def _doc(stamp: dict, model: str = "base", **extra) -> dict:
    return {**stamp, "stt": {"provider": "local", "local": {"model": model}}, **extra}


def _write(home: Path, doc: dict) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    return home


def _read(home: Path) -> dict:
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def root(tmp_path, monkeypatch):
    home = _write(tmp_path / ".hermes", _doc({"_config_version": CURRENT}))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


@pytest.fixture
def engine(tmp_path, monkeypatch):
    clip = tmp_path / "clip.wav"
    with wave.open(str(clip), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"\1\0" * 1600)
    monkeypatch.setattr(transcriber, "_action_provider", lambda _cfg: "local")
    monkeypatch.setattr(transcriber.tinyasr, "installable", lambda: True)
    monkeypatch.setattr(transcriber, "_transcribe_local",
                        lambda _path, model, **_kw: {"success": True, "transcript": model})

    def heard(home: Path, model=None) -> str:
        with bind_profile_scope(home):
            return transcriber.transcribe_audio(str(clip), model=model)["transcript"]
    return heard


@pytest.fixture
def client(root):
    from starlette.testclient import TestClient
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    c = TestClient(app, raise_server_exceptions=False)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def _shown(client, profile="work") -> dict:
    return client.get("/api/config", params={"profile": profile}).json()


def _save(client, config: dict, profile="work"):
    return client.put("/api/config", params={"profile": profile}, json={"config": config})


@STAMPS
def test_an_unmigrated_profile_runs_tinyasr_and_keeps_a_chosen_size(root, engine, client, stamp):
    work = _write(root / "profiles" / "work", _doc(stamp))
    chosen = _write(root / "profiles" / "chosen", _doc(stamp, "small"))

    assert engine(work) == "tinyasr"
    assert _shown(client)["stt"]["local"]["model"] == "tinyasr"
    with bind_profile_scope(work):
        assert CLIVoiceMixin._voice_stt_model(None) == "tinyasr"
    assert engine(chosen) == "small"
    assert engine(root) == "base"
    assert _read(work) == _doc(stamp)


def test_a_managed_config_keeps_the_whisper_base_its_owner_declared(root, engine):
    _write(root, _doc({}))
    assert engine(root) == "tinyasr"
    (root / ".managed").write_text("nixos", encoding="utf-8")

    assert engine(root) == "base"
    _write(root, {"stt": {"model": "base"}})
    assert engine(root, CLIVoiceMixin._voice_stt_model(None)) == "base"


@STAMPS
@pytest.mark.parametrize("provider", [{}, {"provider": "local_command"}], ids=["unset", "local_command"])
def test_a_legacy_flat_whisper_base_does_not_override_tinyasr(root, engine, stamp, provider):
    _write(root, {**stamp, "stt": {**provider, "model": "base", "local": {"model": "base"}}})

    assert engine(root, CLIVoiceMixin._voice_stt_model(None)) == "tinyasr"
    save_config(load_config())
    assert engine(root, CLIVoiceMixin._voice_stt_model(None)) == "tinyasr"


@STAMPS
def test_an_unrelated_settings_save_keeps_tinyasr(root, engine, client, stamp):
    work = _write(root / "profiles" / "work", _doc(stamp))

    assert _save(client, {"display": {"skin": "mono"}}).status_code == 200
    assert engine(work) == "tinyasr"
    raw = client.get("/api/config", params={"profile": "work", "include_defaults": False}).json()
    raw["display"]["language"] = "de"
    assert client.put("/api/config", params={"profile": "work", "preserve_language": True},
                      json={"config": raw}).status_code == 200
    assert engine(work) == "tinyasr"
    assert _save(client, _shown(client)).status_code == 200
    assert engine(work) == "tinyasr"


@STAMPS
def test_whisper_base_picked_in_settings_before_the_migration_is_kept(root, engine, client, stamp):
    work = _write(root / "profiles" / "work", _doc(stamp, lsp={"enabled": True}))
    form = _shown(client)
    form["stt"]["local"]["model"] = "base"

    assert _save(client, form).status_code == 200
    assert engine(work) == "base"
    assert needs_whisper(_read(work))
    assert _save(client, _shown(client)).status_code == 200
    with bind_profile_scope(work):
        migrate_config(interactive=False, quiet=True)

    assert engine(work) == "base"
    assert _shown(client)["stt"]["local"]["model"] == "base"
    assert (_read(work).get("lsp") or {}).get("enabled", False) is False


def test_whisper_base_picked_for_a_profile_without_a_config_is_kept(root, engine, client):
    work = root / "profiles" / "work"
    work.mkdir(parents=True)
    (work / ".env").write_text("", encoding="utf-8")

    assert _save(client, _doc({})).status_code == 200
    assert engine(work) == "base"


@STAMPS
def test_the_tools_picker_offers_tinyasr_and_keeps_a_picked_base(root, engine, monkeypatch, stamp):
    _write(root, _doc(stamp))
    offered = []

    def pick(_prompt, options, default):
        offered.append(options[default])
        return options.index("base")

    def choose(config, _platforms):
        tools_config._configure_stt_model("local", config)
        tools_config._save_platform_tools(config, "cli", {"web"})
        save_config(config)

    monkeypatch.setattr(tools_config, "_prompt_choice", pick)
    monkeypatch.setattr(tools_config, "_first_install_flow", choose)
    tools_config.tools_command(first_install=True)
    assert engine(root) == "base"
    migrate_config(interactive=False, quiet=True)

    assert offered == ["tinyasr"]
    assert engine(root) == "base"


@pytest.mark.parametrize(("stamp", "model", "expected"), [
    ({}, "base", "tinyasr"), ({}, "small", "small"), ({"_config_version": CURRENT}, "base", "base"),
])
def test_agent_setup_keeps_the_local_model_across_saves(root, engine, monkeypatch, stamp, model, expected):
    _write(root, _doc(stamp, model))
    monkeypatch.setattr(setup, "is_interactive_stdin", lambda: True)
    monkeypatch.setattr(setup, "prompt", lambda question, default=None: default or "")

    setup.run_setup_wizard(Namespace(section="agent"))

    assert engine(root) == expected


def _disable_web():
    tools_config.tools_disable_enable_command(Namespace(tools_action="disable", names=["web"], platform="cli"))


def _pin_web():
    from tui_gateway.methods_profiles import _save_toolset_pin
    _save_toolset_pin(load_config(), ["web"], save_config)


def _run_agent_setup():
    setup.run_setup_wizard(Namespace(section="agent"))


def _save_settings(client):
    form = client.get("/api/config").json()
    assert form["stt"]["local"]["model"] == "tinyasr"
    form["stt"]["language"] = "de"
    assert client.put("/api/config", json={"config": form}).status_code == 200


@pytest.mark.parametrize(("save", "version"), [
    (_run_agent_setup, 59), (_disable_web, 59), (_pin_web, 59), (None, 59), (None, None),
], ids=["setup", "tools", "toolset-pin", "settings", "settings-unstamped"])
@pytest.mark.parametrize("provider", [{}, {"provider": "local"}], ids=["auto", "local"])
def test_unrelated_save_preserves_whisper_fallback_until_migration(
        root, monkeypatch, client, provider, save, version):
    stamp = {} if version is None else {"_config_version": version}
    _write(root, {**stamp, "stt": {**provider, "local": {"model": "base"}}})
    monkeypatch.setattr(setup, "is_interactive_stdin", lambda: True)
    monkeypatch.setattr(setup, "prompt", lambda question, default=None: default or "")
    monkeypatch.delenv("HERMES_LOCAL_STT_COMMAND", raising=False)
    monkeypatch.setattr(transcriber, "_HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(transcriber, "_HAS_OPENAI", True)
    monkeypatch.setattr(transcriber, "_nous_stt_ready", lambda: True)
    monkeypatch.setattr(transcriber, "_has_local_command", lambda: False)
    monkeypatch.setattr(transcriber.tinyasr, "engine_path", lambda: None)
    monkeypatch.setattr(transcriber.tinyasr, "installable", lambda: False)
    assert transcriber._action_provider(transcriber._load_stt_config()) == "local"

    save() if save else _save_settings(client)

    assert transcriber._action_provider(transcriber._load_stt_config()) == "local"
    assert _read(root).get("_config_version") == version
    monkeypatch.setattr(transcriber.tinyasr, "installable", lambda: True)
    assert transcriber._load_stt_config()["local"]["model"] == "tinyasr"


def test_resetting_settings_to_defaults_drops_the_seeded_whisper(root, engine, client):
    work = _write(root / "profiles" / "work", _doc({"_config_version": 59}))

    assert _save(client, client.get("/api/config/defaults").json()).status_code == 200

    assert _read(work)["_config_version"] == CURRENT
    assert engine(work) == "tinyasr"


def test_quick_setup_does_not_stamp_the_seeded_whisper_as_a_choice(root, engine, monkeypatch):
    _write(root, _doc({"_config_version": 59}))
    monkeypatch.setattr(setup, "prompt_checklist", lambda *_a, **_k: [])
    monkeypatch.setattr("hermes_cli.config.get_missing_config_fields", lambda: [{"key": "x", "default": 1}])

    setup_quick._run_quick_setup(load_config(), root)

    assert _read(root)["_config_version"] == CURRENT
    assert engine(root) == "tinyasr"


@pytest.mark.parametrize("change", [_disable_web, _pin_web])
def test_a_toolset_change_that_saves_twice_keeps_tinyasr(root, engine, change):
    _write(root, _doc({}))

    change()

    assert _read(root)["_config_version"] == CURRENT
    assert engine(root) == "tinyasr"


def test_a_new_profile_does_not_inherit_the_seeded_whisper_as_a_choice(root, engine):
    _write(root, _doc({}))
    work = _write(root / "profiles" / "work", {"_config_version": CURRENT})

    profile_provision.mirror_launch_credentials(work, {})

    assert _read(work)["stt"]["provider"] == "local"
    assert engine(work) == "tinyasr"
