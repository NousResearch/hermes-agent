"""config.yaml ``whatsapp.web_version``: the operator pin for the WhatsApp Web build the Baileys bridge
presents, for when automatic resolution keeps getting 405 (#88516). It reaches the bridge's spawn env in
gateway and pairing modes, belongs to one profile, and a malformed value refuses instead of connecting."""

import asyncio
import itertools
from types import SimpleNamespace

import pytest

from gateway.config import Platform

_PIN = "2.3000.1056795695"


def _home(root, name, whatsapp_yaml):
    home = root / name
    home.mkdir()
    (home / "config.yaml").write_text(f"whatsapp:\n{whatsapp_yaml}", encoding="utf-8")
    return home


def _gateway_bridge_env(home, monkeypatch):
    from gateway.config import load_gateway_config
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter

    monkeypatch.setenv("HERMES_HOME", str(home))
    adapter = WhatsAppAdapter(load_gateway_config().platforms[Platform.WHATSAPP])
    return adapter, adapter._bridge_env()


def test_pin_reaches_only_its_own_profiles_bridge(tmp_path, monkeypatch):
    from plugins.platforms.whatsapp.adapter import _bridge_config_fingerprint

    monkeypatch.setenv("WHATSAPP_ENABLED", "true")
    # A value in the launching process's env is no pin for any profile.
    monkeypatch.setenv("WHATSAPP_WEB_VERSION", "2.3000.1")
    pinned = _home(tmp_path, "pinned", f'  web_version: "{_PIN}"\n')
    automatic = _home(tmp_path, "automatic", "  reply_prefix: \"\"\n")

    _, pinned_env = _gateway_bridge_env(pinned, monkeypatch)
    _, automatic_env = _gateway_bridge_env(automatic, monkeypatch)

    assert pinned_env["WHATSAPP_WEB_VERSION"] == _PIN
    assert "WHATSAPP_WEB_VERSION" not in automatic_env
    # A changed pin changes the spawn fingerprint, so an adopted bridge running the old one restarts.
    assert _bridge_config_fingerprint(pinned_env) != _bridge_config_fingerprint(automatic_env)

    # Dashboard pairing, run in each profile's scope, hands bridge.js the same answer.
    from gateway.platforms import whatsapp_common
    from hermes_cli.web_routers import messaging
    import hermes_constants

    bridge = tmp_path / "bridge"
    bridge.mkdir()
    (bridge / "bridge.js").write_text("", encoding="utf-8")
    monkeypatch.setattr(whatsapp_common, "resolve_whatsapp_bridge_dir", lambda: bridge)
    monkeypatch.setattr(hermes_constants, "find_node_executable", lambda name: "/usr/bin/node")
    monkeypatch.setattr(messaging, "_ensure_whatsapp_bridge_dependencies", lambda _dir: None)
    spawned = []
    monkeypatch.setattr(messaging, "spawn_owned", lambda argv, **kw: spawned.append(kw["env"]) or SimpleNamespace())
    for home in (pinned, automatic):
        monkeypatch.setenv("HERMES_HOME", str(home))
        messaging._spawn_whatsapp_pairing_process(home / "session", "bot", messaging._validated_web_version())
    assert [env.get("WHATSAPP_WEB_VERSION") for env in spawned] == [_PIN, None]


# Every place config.yaml may carry a WhatsApp setting, as a path into the YAML document.
_PIN_SITES = (
    ("whatsapp", "web_version"), ("whatsapp", "extra", "web_version"),
    ("platforms", "whatsapp", "web_version"), ("platforms", "whatsapp", "extra", "web_version"),
    ("platforms", "WhatsApp", "extra", "web_version"),
    ("gateway", "platforms", "whatsapp", "web_version"), ("gateway", "platforms", "whatsapp", "extra", "web_version"),
    ("gateway", "whatsapp", "web_version"),
)


def _place(doc: dict, path: tuple, value: str) -> dict:
    node = doc
    for part in path[:-1]:
        node = node.setdefault(part, {})
    node[path[-1]] = value
    return doc


def test_pairing_reads_the_pin_the_gateway_bridge_gets_for_every_layout(tmp_path, monkeypatch):
    """Pairing and the gateway agree for every combination of pin sites, a managed overlay pinning
    one, a legacy gateway.json, and a config.yaml the gateway cannot process."""
    import json

    from gateway.config import load_gateway_config
    from gateway.platforms.whatsapp_common import web_version_from_config
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter

    monkeypatch.setenv("WHATSAPP_ENABLED", "true")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    def agree(doc: dict) -> object:
        (home / "config.yaml").write_text(json.dumps(doc), encoding="utf-8")  # JSON is YAML
        gateway_pin = WhatsAppAdapter(load_gateway_config().platforms[Platform.WHATSAPP])._web_version_pin
        assert web_version_from_config(home) == gateway_pin, doc
        return gateway_pin

    for size in range(len(_PIN_SITES) + 1):
        for sites in itertools.combinations(range(len(_PIN_SITES)), size):
            doc: dict = {}
            for site in sites:
                _place(doc, _PIN_SITES[site], f"2.3000.{site + 1}")
            assert (agree(doc) is None) == (not sites), doc

    # An administrator's pin outranks the user's, for pairing too.
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(json.dumps({"whatsapp": {"web_version": "2.3000.111"}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    assert agree(_place({}, ("platforms", "whatsapp", "extra", "web_version"), "2.3000.222")) == "2.3000.111"
    for site in _PIN_SITES:
        agree(_place({}, site, "2.3000.222"))
    monkeypatch.delenv("HERMES_MANAGED_DIR")

    # The legacy gateway.json layer, and a config.yaml the gateway ignores (another platform's
    # malformed block): both readers agree, and pairing never crashes on it.
    (home / "gateway.json").write_text(
        json.dumps({"platforms": {"whatsapp": {"enabled": True, "extra": {"web_version": "2.3000.333"}}}}), encoding="utf-8")
    assert agree({}) == "2.3000.333"
    assert agree({"whatsapp": {"web_version": _PIN}, "platforms": {"telegram": {"extra": None}}}) == "2.3000.333"


@pytest.mark.parametrize("value", ["٢.٣٠٠٠.١٢٣", "2.3000.4294967296", [2.3, 1, 0], [2, 3000, True], "2.3000"])
def test_cli_pairing_refuses_a_pin_the_bridge_would_refuse_before_clearing_the_session(tmp_path, monkeypatch, value):
    """bridge.js accepts only three ASCII uint32 parts; Python must refuse the rest BEFORE `hermes whatsapp`
    offers to clear the linked session, or the session is gone and the bridge then refuses the pin."""
    import json
    import subprocess

    from hermes_cli import main, main_platform_setup as setup
    from gateway.platforms import whatsapp_common

    home = tmp_path / "home"
    session = home / "whatsapp" / "session"
    session.mkdir(parents=True)
    (session / "creds.json").write_text('{"me":{"id":"15550001111:1@s.whatsapp.net"}}', encoding="utf-8")
    (home / "config.yaml").write_text(json.dumps({"whatsapp": {"web_version": value}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    bridge = tmp_path / "bridge"
    bridge.mkdir()
    (bridge / "bridge.js").write_text("", encoding="utf-8")
    monkeypatch.setattr(whatsapp_common, "resolve_whatsapp_bridge_dir", lambda: bridge)
    monkeypatch.setattr(main, "_require_tty", lambda _name: None)
    monkeypatch.setattr(main, "get_hermes_home", lambda: home)
    monkeypatch.setattr(setup, "_whatsapp_choose_mode", lambda *_a: "bot")
    monkeypatch.setattr(setup, "_whatsapp_allowed_users", lambda *_a: None)
    monkeypatch.setattr(setup, "_whatsapp_install_bridge", lambda _dir: True)
    monkeypatch.setattr(setup, "_yes_no", lambda *_a: pytest.fail("re-pair prompt reached with a malformed pin"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("pairing bridge spawned"))

    setup.cmd_whatsapp(SimpleNamespace(passkey_browser=None))

    assert (session / "creds.json").is_file()


def test_malformed_pin_refuses_before_any_bridge_starts(tmp_path, monkeypatch):
    from hermes_cli.web_routers import messaging
    import plugins.platforms.whatsapp.adapter as wa

    monkeypatch.setenv("WHATSAPP_ENABLED", "true")
    home = _home(tmp_path, "bad", '  web_version: "2.3000"\n')
    from gateway.config import load_gateway_config
    monkeypatch.setenv("HERMES_HOME", str(home))
    adapter = wa.WhatsAppAdapter(load_gateway_config().platforms[Platform.WHATSAPP])
    monkeypatch.setattr(wa, "find_node_executable", lambda name: "/usr/bin/node")
    monkeypatch.setattr(wa, "_spawn_bridge_process", lambda *a, **k: pytest.fail("bridge spawned"))

    assert asyncio.run(adapter.connect()) is False
    assert adapter._fatal_error_code == "whatsapp_web_version_invalid"
    assert not adapter._fatal_error_retryable
    assert "2.3000.1023456789" in adapter._fatal_error_message and "'2.3000'" in adapter._fatal_error_message

    # Dashboard re-pair refuses before it moves the linked session aside for a pairing the pin would fail.
    from fastapi import HTTPException
    from hermes_cli import web_models

    session = home / "platforms" / "whatsapp" / "session"
    session.mkdir(parents=True)
    (session / "creds.json").write_text('{"me":{"id":"15550001111:1@s.whatsapp.net"}}', encoding="utf-8")
    monkeypatch.setattr(messaging, "spawn_owned", lambda *a, **k: pytest.fail("pairing bridge spawned"))
    with pytest.raises(HTTPException) as refused:
        asyncio.run(messaging.start_whatsapp_onboarding(web_models.WhatsAppOnboardingStart(reset_session=True)))
    assert refused.value.status_code == 400 and "whatsapp.web_version" in refused.value.detail
    assert (session / "creds.json").is_file()


def test_dashboard_pairing_launches_with_the_pin_it_validated(tmp_path, monkeypatch):
    """A config edit between the start route's check and the queued worker cannot swap in an
    unvalidated pin: the worker launches with the one validated before the session was touched."""
    from gateway.platforms import whatsapp_common
    from hermes_cli import web_models
    from hermes_cli.web_routers import messaging
    import hermes_constants

    home = _home(tmp_path, "dash", f'  web_version: "{_PIN}"\n')
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    messaging._whatsapp_onboarding_sessions.clear()
    queued = []

    class Thread:
        def __init__(self, *, target, args, daemon, kwargs=None, name=None):
            self.args = args

        def start(self):
            queued.append(self.args)

    monkeypatch.setattr(messaging.threading, "Thread", Thread)
    monkeypatch.setattr(messaging.threading, "Timer", lambda *a, **k: SimpleNamespace(start=lambda: None, cancel=lambda: None, daemon=True))
    bridge = tmp_path / "bridge"
    bridge.mkdir()
    (bridge / "bridge.js").write_text("", encoding="utf-8")
    monkeypatch.setattr(whatsapp_common, "resolve_whatsapp_bridge_dir", lambda: bridge)
    monkeypatch.setattr(hermes_constants, "find_node_executable", lambda name: "/usr/bin/node")
    monkeypatch.setattr(messaging, "_ensure_whatsapp_bridge_dependencies", lambda _dir: None)
    spawned = []
    monkeypatch.setattr(messaging, "spawn_owned", lambda argv, **kw: spawned.append(kw["env"]) or SimpleNamespace(
        stdout=(), wait=lambda: 0, poll=lambda: 0, pid=1))
    monkeypatch.setattr(messaging, "release_process_group_once_empty", lambda *a, **k: None)

    asyncio.run(messaging.start_whatsapp_onboarding(web_models.WhatsAppOnboardingStart()))
    (home / "config.yaml").write_text('whatsapp:\n  web_version: "latest"\n', encoding="utf-8")
    messaging._run_whatsapp_pairing(*queued[0])

    assert [env.get("WHATSAPP_WEB_VERSION") for env in spawned] == [_PIN]
