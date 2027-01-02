import zipfile

import pytest

from .helpers import _backup, _fresh_telegram, _import, _write


@pytest.mark.parametrize("profile, key", [
    (False, "\ufeffTELEGRAM_BOT_TOKEN"), (False, "'TELEGRAM_BOT_TOKEN'"),
    (False, "export\tTELEGRAM_BOT_TOKEN"), (True, "\ufeffTELEGRAM_BOT_TOKEN"),
])
def test_transfer_dotenv_spelling_arrives_off(homes, monkeypatch, profile, key):
    from gateway.config import Platform, load_gateway_config
    from hermes_cli.dotenv_parser import load_dotenv_dict
    from hermes_cli.web_server_messaging import _write_platform_enabled

    src, dst, tmp = homes
    for home in (src, dst):
        (home / "config.yaml").unlink()
        (home / ".env").unlink()
    rel = "profiles/work" if profile else "."
    _write(src / rel, ".env", f"{key}=telegram-token\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)
    home = dst / rel
    assert (home / ".env").read_bytes() == (src / rel / ".env").read_bytes()
    assert _fresh_telegram(home, tmp) == (False, "telegram-token")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", load_dotenv_dict(home / ".env", lookup_env={})["TELEGRAM_BOT_TOKEN"])
    assert not load_gateway_config().platforms[Platform.TELEGRAM].enabled
    _write_platform_enabled("telegram", True)
    bot = load_gateway_config().platforms[Platform.TELEGRAM]
    assert bot.enabled and bot.token == "telegram-token"


@pytest.mark.parametrize("config_position", [0, 1, 2])
@pytest.mark.parametrize("dot_first", [False, True])
def test_messaging_reads_last_published_dotenv(homes, monkeypatch, capsys, config_position, dot_first):
    src, dst, tmp = homes
    (dst / ".env").unlink()
    _write(src, "config.yaml", "{}")
    _write(src, ".env", "TELEGRAM_BOT_TOKEN=dummy-token\n")
    names = ("./.env", ".env") if dot_first else (".env", "./.env")
    with zipfile.ZipFile(_backup(monkeypatch, src, tmp / "src.zip")) as backup:
        members = [(names[0], b"X=y\n"), (names[1], backup.read(".env"))]
        members.insert(config_position, ("config.yaml", backup.read("config.yaml")))
        with zipfile.ZipFile(tmp / "ordered.zip", "w") as archive:
            for name, data in members:
                archive.writestr(name, data)
    _import(monkeypatch, dst, tmp / "ordered.zip", keep_host=True, messaging_off=True)
    assert (dst / ".env").read_bytes() == (src / ".env").read_bytes()
    assert _fresh_telegram(dst, tmp) == (False, "dummy-token")
    assert "Messaging switched off: Telegram" in capsys.readouterr().out


@pytest.mark.parametrize("with_config", [False, True])
def test_messaging_reads_sanitized_profile_without_rewriting(homes, monkeypatch, capsys, with_config):
    src, dst, tmp = homes
    _write(src, "config.yaml", "{}")
    (src / ".env").unlink()
    raw = b"# \xff\nTELEGRAM_BOT_TOKEN\xc2\xa0=dummy-token"
    work = src / "profiles/work"
    _write(work, "SOUL.md", "work")
    if with_config:
        _write(work, "config.yaml", "{}")
    (work / ".env").write_bytes(raw)
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)
    home = dst / "profiles/work"
    assert (home / ".env").read_bytes() == raw
    assert _fresh_telegram(home, tmp) == (False, "dummy-token")
    assert "Messaging switched off: Telegram" in capsys.readouterr().out
