"""GET /api/meetings/routes: a read-only inventory that never presumes a route private.

Invariants: installed reviewed meeting plugins are recognised only through the installer-owned
catalog record and are never private; a look-alike without that record is unverified and disabled;
the inventory imports no plugin and writes nothing. Only built-in Local Whisper reached from the
same device counts as private.
"""

import json

import pytest
from starlette.testclient import TestClient

from hermes_constants import get_hermes_home


def _client(host: str) -> TestClient:
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    c = TestClient(app, raise_server_exceptions=False, client=(host, 50000))
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def _plugin(home, dir_name: str, sentinel) -> None:
    plugin_dir = home / "plugins" / dir_name
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(f"name: {dir_name}\nversion: 1.0.0\n", encoding="utf-8")
    # Importing the plugin would leave the sentinel behind: the inventory must never load plugin code.
    (plugin_dir / "__init__.py").write_text(
        f"open({str(sentinel)!r}, 'w').write('imported')\ndef register(ctx):\n    pass\n", encoding="utf-8")


def test_catalog_meeting_plugins_are_classified_from_the_install_record_without_loading(
        _isolate_hermes_home, tmp_path):
    home = get_hermes_home()
    sentinel = tmp_path / "imported"
    _plugin(home, "meeting-overlay", sentinel)
    _plugin(home, "google-meet", sentinel)  # look-alike: same name, no catalog install record
    metadata = home / "plugins" / ".install-metadata.json"
    metadata.write_text(json.dumps({"meeting-overlay": {"catalog": {
        "name": "meeting-overlay", "tier": "community", "sha": "a" * 40, "pin": "a" * 40}}}), encoding="utf-8")
    config = home / "config.yaml"
    config.write_text("plugins:\n  enabled:\n    - meeting-overlay\n    - google-meet\n", encoding="utf-8")
    before = (config.read_bytes(), metadata.read_bytes())

    resp = _client("127.0.0.1").get("/api/meetings/routes")

    assert resp.status_code == 200, resp.text
    body = resp.json()
    routes = {r["id"]: r for r in body["routes"]}
    overlay, lookalike = routes["meeting-overlay"], routes["google-meet"]
    assert overlay["provenance"] == "installer_record" and overlay["enabled"] == "enabled"
    assert overlay["processing"] == "hosted" and overlay["installs_daemon"] is True
    assert overlay["daemon_disclosure"] and "system_audio" in overlay["permissions"]
    assert overlay["private_local"] is False and overlay["consent_required"] is True
    assert lookalike["provenance"] == "name_match_unverified" and lookalike["processing"] == "unknown"
    assert lookalike["available"] is False and lookalike["private_local"] is False
    assert all(not r["private_local"] for r in body["routes"] if r["source"] == "catalog")
    assert body["read_only"] is True
    assert not sentinel.exists(), "the inventory imported plugin code"
    assert (config.read_bytes(), metadata.read_bytes()) == before, "the inventory wrote config or records"


def test_inventory_creates_no_plugins_dir_and_reads_the_canonical_host_os(_isolate_hermes_home, monkeypatch):
    from hermes_platform.host import facts
    from speech.meetings import inventory

    plugins = get_hermes_home() / "plugins"
    assert not plugins.exists()

    resp = _client("127.0.0.1").get("/api/meetings/routes")

    assert resp.status_code == 200, resp.text
    assert [r["source"] for r in resp.json()["routes"]] == ["builtin"]
    assert not plugins.exists(), "a read-only inventory created the profile's plugins directory"
    # One host-fact source: the OS comes from hermes_platform, mapped to catalog names here only.
    monkeypatch.setattr(facts, "os_family", lambda: "darwin")
    assert inventory.current_platform() == "macos"
    monkeypatch.setattr(facts, "os_family", lambda: "win32")
    assert inventory.current_platform() == "windows"


@pytest.mark.parametrize("stt_yaml,fw_installed,host,classification,private", [
    ("stt:\n  provider: local\n", True, "127.0.0.1", "local_verified", True),
    ("stt:\n  provider: local\n", True, "203.0.113.7", "local_verified", False),  # another device
    ("stt:\n  provider: local_command\n", False, "127.0.0.1", "local_unverified", False),
    ("stt:\n  provider: my-plugin-stt\n", True, "127.0.0.1", "unknown", False),
    ("stt:\n  provider: groq\n", True, "127.0.0.1", "hosted", False),
    ("stt:\n  enabled: false\n", True, "127.0.0.1", "unavailable", False),
])
def test_only_builtin_local_whisper_on_the_same_device_is_private(
        _isolate_hermes_home, monkeypatch, stt_yaml, fw_installed, host, classification, private):
    from speech.transcription import transcriber

    monkeypatch.setattr(transcriber, "_HAS_FASTER_WHISPER", fw_installed)
    monkeypatch.setenv("HERMES_LOCAL_STT_COMMAND", "true {input_path} {output_dir}")
    (get_hermes_home() / "config.yaml").write_text(stt_yaml, encoding="utf-8")

    body = _client(host).get("/api/meetings/routes").json()

    stt = body["local_stt"]
    builtin = body["routes"][0]
    assert (stt["classification"], stt["private"]) == (classification, private), stt
    assert builtin["id"] == "builtin:local-dictation" and builtin["private_local"] is private
    assert builtin["captures_system_audio"] is False and builtin["joins_call"] is False
    assert body["bot_free_private_available"] is private
    destination = builtin["destinations"][0]
    if not private:
        assert "on this device" not in destination["label"]
        assert destination["kind"] != "local"
