"""Speech-to-text on a Nous subscription moves to the free local default once (v69), on every config and surface."""
import copy
from pathlib import Path
from types import SimpleNamespace as Namespace

import pytest

import hermes_yaml as yaml
from agent.runtime_scope import bind_profile_scope
from hermes_cli import nous_subscription, profile_provision, tools_config, tools_config_providers
from hermes_cli.config import DEFAULT_CONFIG, load_config, migrate_config, save_config, set_config_value
from speech.transcription import tinyasr, transcriber

CURRENT = DEFAULT_CONFIG["_config_version"]
NOUS = {"provider": "nous"}
LEGACY = {"provider": "openai", "use_gateway": True}
STAMPS = pytest.mark.parametrize("stamp", [{"_config_version": 68}, {}], ids=["stamped", "unstamped"])


def _write(home: Path, stt: dict, stamp: dict, **extra) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump({**stamp, "stt": stt, **extra}), encoding="utf-8")
    return home


def _read(home: Path) -> dict:
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def root(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_LOCAL_STT_COMMAND", raising=False)
    monkeypatch.setattr(tinyasr, "engine_path", lambda: Path("hermes-asr"))
    monkeypatch.setattr(transcriber, "_HAS_OPENAI", True)
    monkeypatch.setattr(transcriber, "_openai_audio_unavailable_reason", lambda: None)
    return home


@pytest.fixture
def client(root):
    from starlette.testclient import TestClient
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    c = TestClient(app, raise_server_exceptions=False)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def _runs(home: Path) -> str:
    """The engine a recording of this agent goes to: ``local``, or ``openai`` (the Nous gateway)."""
    with bind_profile_scope(home):
        return transcriber._action_provider(transcriber._load_stt_config())


def _migrate(home: Path) -> dict:
    with bind_profile_scope(home):
        return migrate_config(interactive=False, quiet=True)


@pytest.mark.parametrize(("stt", "kept"), [
    (NOUS, {}), (LEGACY, {}), ({"use_gateway": True}, {}),
    ({**NOUS, "openai": {"model": "whisper-1", "timeout": 90}, "language": "de", "prompt": "Hermes"},
     {"openai": {"model": "whisper-1", "timeout": 90}, "language": "de", "prompt": "Hermes"}),
])
@pytest.mark.parametrize("stamp", [{"_config_version": 59}, {"_config_version": 68}, {}])
def test_an_update_moves_the_unchosen_nous_selection_once(root, stt, kept, stamp):
    work = _write(root / "profiles" / "work", stt, stamp)
    assert _runs(work) == "local"  # also before any migration reaches the file

    notes = [note for note in _migrate(work)["config_added"] if "Nous" in note]

    assert (_read(work).get("stt") or {}) == kept
    assert len(notes) == 1 and "hermes -p work config set stt.provider nous" in notes[0]
    settled = (work / "config.yaml").read_bytes()
    _migrate(work)
    assert (work / "config.yaml").read_bytes() == settled
    with bind_profile_scope(work):
        set_config_value("stt.provider", "nous")  # the way back the note names
    _migrate(work)
    assert _runs(work) == "openai"


@pytest.mark.parametrize("stt", [
    {**NOUS, "openai": {"model": "gpt-4o-transcribe"}}, {**LEGACY, "openai": {"model": "gpt-transcribe"}},
    {**NOUS, "openai": {"base_url": "http://speech.lan/v1"}}, {**NOUS, "openai": {"api_key": "own"}},
    {"provider": "openai"}, {"provider": "groq", "use_gateway": True}, {"provider": "local", "local": {"model": "small"}},
    {**NOUS, "enabled": False}, {**NOUS, "language": "ca"}, {**NOUS, "openai": {"language": "ca"}},
    {**NOUS, "language": "fr", "openai": {"language": "de"}}, {**NOUS, "language": "ca", "local": {"language": "fr"}},
    {**NOUS, "local": {"model": "small"}},
])
@STAMPS
def test_a_choice_and_what_tinyasr_cannot_serve_stay(root, stt, stamp):
    _write(root, stt, stamp)
    before = _runs(root)

    _migrate(root)

    assert _read(root)["stt"] == stt
    assert _runs(root) == before


@pytest.mark.parametrize("keep", ["no-engine", "managed", {"provider": "nous"}, {"language": "ca"},
                                  {"local": {"model": "small"}}, {"openai": {"base_url": "http://speech.lan/v1"}}])
def test_a_machine_without_tinyasr_and_an_administrated_config_stay(root, tmp_path, monkeypatch, keep):
    _write(root, NOUS, {"_config_version": 68})
    if keep == "no-engine":
        monkeypatch.setattr(tinyasr, "engine_path", lambda: None)
        monkeypatch.setattr(tinyasr, "installable", lambda: False)
    elif keep == "managed":
        load_config()  # a managed home is laid out by its package manager
        (root / ".managed").write_text("nixos", encoding="utf-8")
    else:
        _write(tmp_path / "policy", keep, {})
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "policy"))

    assert _runs(root) == "openai"
    _migrate(root)
    assert _runs(root) == "openai"


def _pick_in_tools(home, client, monkeypatch):
    row = next(r for r in tools_config.TOOL_CATEGORIES["stt"]["providers"] if r.get("managed_nous_feature"))
    monkeypatch.setattr(tools_config_providers, "_nous_provider_gate", lambda *_a, **_k: True)
    with bind_profile_scope(home):
        config = tools_config.working_config(load_config())
        tools_config_providers._configure_provider(row, config)
        tools_config._save_platform_tools(config, "cli", {"web"})
        save_config(config)


def _pick_in_desktop(home, client, monkeypatch):
    row = next(r for r in tools_config.TOOL_CATEGORIES["stt"]["providers"] if r.get("managed_nous_feature"))
    monkeypatch.setattr(tools_config_providers, "_visible_providers", lambda *_a, **_k: [row])
    answer = client.put("/api/tools/toolsets/stt/provider", params={"profile": "work"}, json={"provider": row["name"]})
    assert answer.status_code == 200, answer.text
    assert answer.json()["written"] == {"stt.provider": "nous"}  # the page showed Local transcription until now


def _pick_in_settings_form(home, client, monkeypatch):
    form = client.get("/api/config", params={"profile": "work"}).json()
    assert "provider" not in form["stt"]
    form["stt"]["provider"] = "nous"
    assert client.put("/api/config", params={"profile": "work"}, json={"config": form}).status_code == 200


def _pick_with_config_set(home, client, monkeypatch):
    with bind_profile_scope(home):
        set_config_value("stt.provider", "nous")


@pytest.mark.parametrize("pick", [_pick_in_tools, _pick_in_desktop, _pick_in_settings_form, _pick_with_config_set])
@pytest.mark.parametrize(("stamp", "stt"), [
    ({"_config_version": 68}, NOUS), ({}, NOUS), ({"_config_version": 66}, {**NOUS, "local": {"model": "base"}})])
def test_nous_picked_before_the_migration_reaches_the_file_is_kept(root, client, monkeypatch, pick, stamp, stt):
    work = _write(root / "profiles" / "work", stt, stamp)
    other = _write(root / "profiles" / "other", stt, stamp)
    assert _runs(work) == "local"

    pick(work, client, monkeypatch)

    assert _runs(work) == "openai"
    assert _runs(other) == "local"
    _migrate(work)
    assert _runs(work) == "openai"


def _save_unrelated(home, client):
    form = client.get("/api/config", params={"profile": "work"}).json()
    form["display"]["skin"] = "mono"
    assert client.put("/api/config", params={"profile": "work"}, json={"config": form}).status_code == 200


def _reset_to_defaults(home, client):
    defaults = client.get("/api/config/defaults").json()
    assert client.put("/api/config", params={"profile": "work"}, json={"config": defaults}).status_code == 200


def _toggle_a_tool(home, client):
    with bind_profile_scope(home):
        tools_config.tools_disable_enable_command(Namespace(tools_action="disable", names=["web"], platform="cli"))


@pytest.mark.parametrize("save", [_save_unrelated, _reset_to_defaults, _toggle_a_tool])
@STAMPS
def test_an_unrelated_save_does_not_turn_the_old_selection_into_a_choice(root, client, save, stamp):
    work = _write(root / "profiles" / "work", LEGACY, stamp)

    save(work, client)

    assert _runs(work) == "local"
    # A save that settles the move itself says so: v69 will not run on that file any more.
    kept = work / "cache" / "left-core-notices.jsonl"
    told = kept.exists() and "hermes -p work config set stt.provider nous" in kept.read_text(encoding="utf-8")
    assert told is (not stamp and _read(work).get("_config_version") == CURRENT)
    _migrate(work)
    assert _runs(work) == "local"


@pytest.mark.parametrize("through", ["settings", "config set"])
@pytest.mark.parametrize(("section", "key", "value"), [("local", "model", "small"), ("local", "language", "ca")])
@STAMPS
def test_a_speech_setting_changed_before_the_migration_does_not_bring_nous_back(
        root, client, through, section, key, value, stamp):
    work = _write(root / "profiles" / "work", NOUS, stamp)
    if through == "settings":
        form = client.get("/api/config", params={"profile": "work"}).json()
        form["stt"][section][key] = value
        assert client.put("/api/config", params={"profile": "work"}, json={"config": form}).status_code == 200
    else:
        with bind_profile_scope(work):
            set_config_value(f"stt.{section}.{key}", value)

    _migrate(work)

    assert _read(work)["stt"] == {section: {key: value}}


@pytest.mark.parametrize("through", ["settings", "config set"])
@STAMPS
def test_going_back_to_the_default_cloud_model_before_the_migration_stays_on_nous(root, client, through, stamp):
    work = _write(root / "profiles" / "work", {**NOUS, "openai": {"model": "gpt-4o-transcribe"}}, stamp)
    if through == "settings":
        form = client.get("/api/config", params={"profile": "work"}).json()
        form["stt"]["openai"]["model"] = "whisper-1"
        assert client.put("/api/config", params={"profile": "work"}, json={"config": form}).status_code == 200
    else:
        with bind_profile_scope(work):
            set_config_value("stt.openai.model", "whisper-1")

    assert _runs(work) == "openai"
    _migrate(work)
    assert _runs(work) == "openai"


def test_a_new_profile_does_not_inherit_the_old_selection_as_a_choice(root):
    _write(root, {**NOUS, "language": "de"}, {})
    work = _write(root / "profiles" / "work", {}, {"_config_version": CURRENT})
    doc = _read(work)
    del doc["stt"]
    (work / "config.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")

    profile_provision.mirror_launch_credentials(work, {})

    assert _read(work)["stt"] == {"language": "de"}


@pytest.mark.parametrize("stt", [{}, NOUS])
def test_signing_in_or_switching_the_model_does_not_write_nous_where_local_works(root, monkeypatch, stt):
    """The automatic writer, and the sign-in checklist confirmed with Enter."""
    account = Namespace(logged_in=True, tool_gateway_entitled=True, tool_gateway_entitled_for=lambda _c: True,
                        paid_service_access=True, tool_access=None, source="test")
    monkeypatch.setattr(nous_subscription, "get_nous_portal_account_info", lambda **_k: account)
    monkeypatch.setattr(nous_subscription, "is_managed_tool_gateway_ready", lambda *_a, **_k: True)
    monkeypatch.setattr(nous_subscription, "resolve_openai_audio_api_key", lambda: "")
    monkeypatch.setattr("hermes_cli.setup.prompt_checklist", lambda _title, _labels, pre_selected: pre_selected)
    _write(root, stt, {"_config_version": 68}, model={"provider": "nous", "default": "m"})
    config = load_config()
    features = nous_subscription.get_nous_subscription_features(config).features["stt"]
    assert not features.managed_by_nous and features.current_provider == "Local transcription"

    written = nous_subscription.apply_nous_managed_defaults(copy.deepcopy(config), enabled_toolsets=["web", "tts"])
    ticked = nous_subscription.prompt_enable_tool_gateway(config)

    assert "tts" in written and "stt" not in written  # text-to-speech keeps its rule
    assert "web" in ticked and "stt" not in ticked
    assert _runs(root) == "local"
    _migrate(root)
    assert _runs(root) == "local"
