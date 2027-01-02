import json

import pytest

from .helpers import (
    _backup,
    _fresh_telegram,
    _import,
    _ordered_config_backup,
    _write,
    _yaml,
)


@pytest.mark.parametrize("value", ["true", "false"])
def test_root_switch_uses_only_transferred_env(homes, monkeypatch, capsys, value):
    src, dst, tmp = homes
    monkeypatch.setenv("BOT_ENABLED", "false" if value == "true" else "true")
    _write(src, ".env", f"BOT_ENABLED={value}\nBOT_TOKEN=kept\n")
    _write(src, "config.yaml", "platforms: {telegram: {enabled: '${BOT_ENABLED}', token: '${BOT_TOKEN}'}}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)
    bot = _yaml(dst / "config.yaml")["platforms"]["telegram"]
    assert bot["token"] == "${BOT_TOKEN}"
    assert bot["enabled"] == (False if value == "true" else "${BOT_ENABLED}")
    assert ("Messaging switched off: Telegram" in capsys.readouterr().out) == (value == "true")


@pytest.mark.parametrize("env_first", [False, True])
@pytest.mark.parametrize("ref, host_on", [
    ("${HERMES_BOT_ENABLED}", True), ("${env:HERMES_BOT_ENABLED}", True),
    ("${BOT_ENABLED}", True), ("${env:BOT_ENABLED}", True), ("${BOT_ENABLED}", False),
])
def test_root_switch_uses_merged_env(homes, monkeypatch, capsys, env_first, ref, host_on):
    src, dst, tmp = homes
    _write(dst, ".env", f"HERMES_BOT_ENABLED={str(host_on).lower()}\n")
    incoming = str(not host_on).lower()
    monkeypatch.setenv("HERMES_BOT_ENABLED", incoming)
    env = f"HERMES_BOT_ENABLED={incoming}\nBOT_ENABLED=${{HERMES_BOT_ENABLED}}\nBOT_TOKEN=kept\n"
    cfg = json.dumps({"platforms": {"telegram": {"enabled": ref, "token": "${BOT_TOKEN}"}}})
    archive = _ordered_config_backup(monkeypatch, src, tmp, ".env", env.encode(), cfg, env_first)
    _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
    assert (dst / ".env").read_bytes() == env.replace(incoming, str(host_on).lower()).encode()
    assert _fresh_telegram(dst, tmp) == (False, "kept")
    assert ("Messaging switched off: Telegram" in capsys.readouterr().out) == host_on
    assert _yaml(dst / "config.yaml")["platforms"]["telegram"]["token"] == "${BOT_TOKEN}"
