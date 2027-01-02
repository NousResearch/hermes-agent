import pytest

from .helpers import _fresh_telegram, _import, _ordered_config_backup


@pytest.mark.parametrize("env_first", [False, True])
@pytest.mark.parametrize("path, raw, cfg", [
    (".env", b"OTHER=dummy-token\nTELEGRAM_BOT_TOKEN=${OTH\x00ER}\n", "{}"),
    (".env", b"BOT_ENABLED=tr\x00ue\n", "platforms: {telegram: {enabled: '${BOT_ENABLED}', token: dummy-token}}"),
    ("./.env", b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}"),
    ("profiles/work/./.env", b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}"),
    (".env", b'NOTE="first\nsecond"\nTELEGRAM_BOT_TOKEN=dummy-token\n', "{}"),
], ids=["nul-token", "nul-switch", "dot-root", "dot-profile", "multiline"])
def test_messaging_matches_restored_dotenv(homes, monkeypatch, capsys, env_first, path, raw, cfg):
    src, dst, tmp = homes
    (dst / ".env").unlink()
    archive = _ordered_config_backup(monkeypatch, src, tmp, path, raw, cfg, env_first)
    _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
    home = (dst / path).parent
    assert (home / ".env").read_bytes() == raw
    assert _fresh_telegram(home, tmp) == (False, "dummy-token")
    assert "Messaging switched off: Telegram" in capsys.readouterr().out
