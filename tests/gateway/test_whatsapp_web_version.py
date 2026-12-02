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
        messaging._spawn_whatsapp_pairing_process(home / "session", "bot")
    assert [env.get("WHATSAPP_WEB_VERSION") for env in spawned] == [_PIN, None]


# Every place config.yaml may carry a WhatsApp setting, as a path into the YAML document.
_PIN_SITES = (
    ("whatsapp", "web_version"), ("whatsapp", "extra", "web_version"),
    ("platforms", "whatsapp", "web_version"), ("platforms", "whatsapp", "extra", "web_version"),
    ("gateway", "platforms", "whatsapp", "web_version"), ("gateway", "platforms", "whatsapp", "extra", "web_version"),
    ("gateway", "whatsapp", "web_version"),
)


def test_pairing_reads_the_pin_the_gateway_bridge_gets_for_every_layout(tmp_path, monkeypatch):
    """Pairing and the gateway agree on every combination of pin sites (each with its own value)."""
    import json

    from gateway.config import load_gateway_config
    from gateway.platforms.whatsapp_common import web_version_from_config
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter

    monkeypatch.setenv("WHATSAPP_ENABLED", "true")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for size in range(len(_PIN_SITES) + 1):
        for sites in itertools.combinations(range(len(_PIN_SITES)), size):
            doc: dict = {}
            for site in sites:
                node = doc
                for part in _PIN_SITES[site][:-1]:
                    node = node.setdefault(part, {})
                node[_PIN_SITES[site][-1]] = f"2.3000.{site + 1}"
            (home / "config.yaml").write_text(json.dumps(doc), encoding="utf-8")  # JSON is YAML
            gateway_pin = WhatsAppAdapter(load_gateway_config().platforms[Platform.WHATSAPP])._web_version_pin
            assert web_version_from_config(home) == gateway_pin, doc
            assert (gateway_pin is None) == (not sites), doc

    # A config.yaml the gateway cannot process (a malformed block of another platform) is ignored
    # by both, never a pairing crash.
    broken = {"whatsapp": {"web_version": _PIN}, "platforms": {"telegram": {"extra": None}}}
    (home / "config.yaml").write_text(json.dumps(broken), encoding="utf-8")
    gateway_pin = WhatsAppAdapter(load_gateway_config().platforms[Platform.WHATSAPP])._web_version_pin
    assert web_version_from_config(home) == gateway_pin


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
