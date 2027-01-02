import json

import pytest

from .helpers import DST_CONFIG, _backup, _import, _tree, _undo_point, _write, _yaml


@pytest.mark.parametrize("spelling", [
    "platforms:\n  telegram:\n    enabled: true\n",
    "gateway:\n  telegram:\n    enabled: true\n",
    "telegram:\n  enabled: true\n",
])
def test_a_bot_switched_off_by_the_transfer_comes_back_on_from_the_messaging_page(homes, monkeypatch, spelling):
    """Every spelling of ``enabled`` the gateway reads: after ``--messaging-off`` the Messaging page's
    switch (``platforms.<id>.enabled``) alone turns the bot back on."""
    from gateway.config import Platform, load_gateway_config
    from hermes_cli.web_server_messaging import _write_platform_enabled
    src, dst, tmp = homes
    _write(src, "config.yaml", spelling)
    _write(src, ".env", "TELEGRAM_BOT_TOKEN=SRC-TG\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SRC-TG")
    assert not load_gateway_config().platforms[Platform.TELEGRAM].enabled

    _write_platform_enabled("telegram", True)

    assert load_gateway_config().platforms[Platform.TELEGRAM].enabled


def test_a_transfer_brings_the_bots_switched_off_and_its_undo_brings_the_cloud_bot_back(homes, monkeypatch, capsys):
    """``--messaging-off``: every bot the backup runs (an ``enabled`` flag or just a token), in the
    root and in a profile, arrives off with its token and settings; the undo (no flag) puts the
    cloud agent's own enabled bot back byte for byte."""
    src, dst, tmp = homes
    _write(src, "config.yaml", "display:\n  skin: ares\nplatforms:\n  telegram:\n    enabled: true\n"
                               "    reply_to_mode: all\ndiscord:\n  require_mention: true\n")
    _write(src, ".env", "TELEGRAM_BOT_TOKEN=SRC-TG\nDISCORD_BOT_TOKEN=SRC-DC\nSLACK_BOT_TOKEN=\n")
    _write(src, "profiles/writer/config.yaml", "platforms:\n  telegram:\n    enabled: true\n")
    _write(src, "profiles/writer/.env", "TELEGRAM_BOT_TOKEN=WRITER-TG\n")
    _write(dst, "config.yaml", DST_CONFIG + "platforms:\n  discord:\n    enabled: true\n")
    _write(dst, ".env", "NOUS_API_KEY=DST-NOUS\nDISCORD_BOT_TOKEN=DST-DC\n")
    before = _tree(dst)
    archive = _backup(monkeypatch, src, tmp / "src.zip")

    _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)

    cfg, writer = _yaml(dst / "config.yaml"), _yaml(dst / "profiles/writer/config.yaml")
    assert cfg["platforms"] == {"telegram": {"enabled": False, "reply_to_mode": "all"},
                                "discord": {"enabled": False}}
    assert cfg["discord"] == {"require_mention": True} and cfg["display"] == {"skin": "ares"}
    assert "slack" not in cfg["platforms"]  # a blank token runs nothing
    assert writer == {"platforms": {"telegram": {"enabled": False}}}
    assert "TELEGRAM_BOT_TOKEN=SRC-TG" in (dst / ".env").read_text()
    assert "DISCORD_BOT_TOKEN=SRC-DC" in (dst / ".env").read_text()
    assert (dst / "profiles/writer/.env").read_text() == "TELEGRAM_BOT_TOKEN=WRITER-TG\n"
    assert "Messaging switched off: Discord, Telegram\n" in capsys.readouterr().out

    from gateway.config import Platform, load_gateway_config
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SRC-TG")
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "SRC-DC")
    gateway = load_gateway_config()
    assert not gateway.platforms[Platform.TELEGRAM].enabled and not gateway.platforms[Platform.DISCORD].enabled
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN"), monkeypatch.delenv("DISCORD_BOT_TOKEN")

    _import(monkeypatch, dst, _undo_point(dst), keep_host=True)
    after = _tree(dst)
    after.pop("state.db"), before.pop("state.db")
    assert after == before and _yaml(dst / "config.yaml")["platforms"] == {"discord": {"enabled": True}}


@pytest.mark.parametrize("empty_config", [False, True])
def test_transfer_token_only_root_arrives_off(homes, monkeypatch, empty_config):
    from gateway.config import Platform, load_gateway_config
    from dotenv import dotenv_values

    src, dst, tmp = homes
    (src / "config.yaml").unlink()
    (dst / "config.yaml").unlink()
    if empty_config:
        _write(dst, "config.yaml", "")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", dotenv_values(dst / ".env")["TELEGRAM_BOT_TOKEN"])
    assert not load_gateway_config().platforms[Platform.TELEGRAM].enabled


@pytest.mark.parametrize("with_config", [False, True])
def test_transfer_legacy_bot_arrives_off(homes, monkeypatch, with_config):
    from gateway.config import Platform, load_gateway_config
    from hermes_cli.web_server_messaging import _write_platform_enabled

    src, dst, tmp = homes
    (src / ".env").unlink()
    (src / "config.yaml").unlink()
    if with_config:
        _write(src, "config.yaml", "display: {skin: ares}\n")
    _write(src, "gateway.json", json.dumps({"platforms": {"telegram": {"enabled": True, "token": "legacy"}}}))
    _write(src, "profiles/work/gateway.json", json.dumps({"platforms": {"telegram": {"enabled": True, "token": "work"}}}))
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    bot = load_gateway_config().platforms[Platform.TELEGRAM]
    assert bot.token == "legacy"
    with monkeypatch.context() as profile:
        profile.setenv("HERMES_HOME", str(dst / "profiles/work"))
        work = load_gateway_config().platforms[Platform.TELEGRAM]
        assert work.token == "work"
        assert not work.enabled
    assert not bot.enabled
    _write_platform_enabled("telegram", True)
    assert load_gateway_config().platforms[Platform.TELEGRAM].enabled


@pytest.mark.parametrize("discord", [True, False])
def test_legacy_null_extra_keeps_transferred_bots_off(homes, monkeypatch, discord):
    from gateway.config import Platform, load_gateway_config
    from hermes_cli.web_server_messaging import _write_platform_enabled

    src, dst, tmp = homes
    _write(src, "config.yaml", "display: {skin: ares}\n")
    _write(src, ".env", "DISCORD_BOT_TOKEN=discord-token\n" if discord else "")
    telegram = {"enabled": True, "token": "legacy", "extra": None}
    _write(src, "gateway.json", json.dumps({"platforms": {"telegram": telegram}}))
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)
    if discord:
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "discord-token")
        assert not load_gateway_config().platforms[Platform.DISCORD].enabled
    assert not load_gateway_config().platforms[Platform.TELEGRAM].enabled
    _write_platform_enabled("telegram", True)
    bot = load_gateway_config().platforms[Platform.TELEGRAM]
    assert bot.enabled and bot.token == "legacy"


def test_bot_env_switch_uses_merged_env(homes, monkeypatch, capsys):
    src, dst, tmp = homes
    _write(dst, ".env", "HERMES_BOT_ENABLED=true\nHERMES_TELEGRAM_TOKEN=\n")
    _write(src, ".env", "HERMES_BOT_ENABLED=false\nWHATSAPP_ENABLED=${HERMES_BOT_ENABLED}\n"
                        "HERMES_TELEGRAM_TOKEN=source\nTELEGRAM_BOT_TOKEN=${HERMES_TELEGRAM_TOKEN}\n")
    _write(src, "config.yaml", "display: {skin: ares}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)
    assert "Messaging switched off: WhatsApp\n" in capsys.readouterr().out
    platforms = _yaml(dst / "config.yaml")["platforms"]
    assert platforms["whatsapp"]["enabled"] is False
    assert "telegram" not in platforms


def test_transfer_profile_plugin_bot_arrives_off(homes, monkeypatch):
    from gateway.config import Platform, load_gateway_config
    from hermes_cli.dotenv_parser import load_dotenv_dict
    from hermes_cli.profile_channels import platform_ids

    src, dst, tmp = homes
    work = src / "profiles/work"
    _write(work, "plugins/workchat/plugin.yaml", "name: workchat\nkind: platform\nversion: '1.0'\n")
    _write(work, "plugins/workchat/__init__.py",
           "def register(ctx):\n"
           "    ctx.register_platform('workchat', 'Work Chat', lambda cfg: object(), lambda: True)\n")
    _write(dst, "profiles/work/.env", "HERMES_BOT_ENABLED=false\n")
    _write(work, ".env", "HERMES_BOT_ENABLED=true\nBOT_ENABLED=${HERMES_BOT_ENABLED}\n")
    monkeypatch.setenv("BOT_ENABLED", "false")
    _write(work, "config.yaml", "plugins: {enabled: [workchat]}\n"
           "platforms: {workchat: {enabled: '${env:BOT_ENABLED}', token: work-token}}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    assert "workchat" not in platform_ids()
    monkeypatch.setenv("HERMES_HOME", str(dst / "profiles/work"))
    profile_env = load_dotenv_dict(dst / "profiles/work/.env", lookup_env={})
    assert profile_env["BOT_ENABLED"] == "true"
    monkeypatch.setenv("BOT_ENABLED", profile_env["BOT_ENABLED"])
    assert "workchat" in platform_ids()
    bot = load_gateway_config().platforms[Platform("workchat")]
    assert bot.token == "work-token"
    assert not bot.enabled


def test_a_declared_profile_plugin_bot_enabled_by_its_shorthand_block_arrives_off(homes, monkeypatch):
    """A later block wins in the gateway's merge: a ``<id>: {enabled: true}`` block beside the
    ``platforms`` entry must lose its flag, or it outvotes the off switch the transfer writes."""
    from gateway.config import Platform, load_gateway_config
    from hermes_cli.config import write_platform_config_field

    src, dst, tmp = homes
    work = src / "profiles/work"
    _write(work, "plugins/workchat/plugin.yaml", "name: workchat\nkind: platform\nversion: '1.0'\n")
    _write(work, "plugins/workchat/__init__.py",
           "def register(ctx):\n"
           "    ctx.register_platform('workchat', 'Work Chat', lambda cfg: object(), lambda: True)\n")
    _write(work, "config.yaml", "plugins: {enabled: [workchat]}\n"
           "workchat: {enabled: true}\nplatforms: {workchat: {token: work-token}}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    monkeypatch.setenv("HERMES_HOME", str(dst / "profiles/work"))
    assert not load_gateway_config().platforms[Platform("workchat")].enabled
    write_platform_config_field("workchat", "enabled", True)
    assert load_gateway_config().platforms[Platform("workchat")].enabled


def test_a_token_bot_a_legacy_gateway_json_disables_still_arrives_off(homes, monkeypatch):
    """The gateway treats only a config.yaml ``false`` as explicit: a ``false`` in gateway.json does
    not stop the env token from enabling the bot, so the transfer must still switch it off."""
    from gateway.config import Platform, load_gateway_config

    src, dst, tmp = homes
    _write(src, "config.yaml", "display:\n  skin: ares\n")
    _write(src, "gateway.json", json.dumps({"platforms": {"telegram": {"enabled": False}}}))
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SRC-TG")
    assert not load_gateway_config().platforms[Platform.TELEGRAM].enabled


def test_a_platform_id_that_names_a_config_section_is_not_switched_off(homes, monkeypatch):
    """Only the platform namespaces declare unregistered bots; an id that is also a Hermes config
    section keeps that section exactly as it is."""
    src, dst, tmp = homes
    _write(src, "profiles/work/config.yaml", "compression: {enabled: false}\n"
           "platforms: {compression: {enabled: true}}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    assert _yaml(dst / "profiles/work/config.yaml")["compression"] == {"enabled": False}


def test_an_inbound_endpoint_spelled_in_capitals_stays_on(homes, monkeypatch):
    """The gateway reads platform keys case-blind: ``API_SERVER`` is the inbound API server,
    which ``--messaging-off`` leaves alone, not an unknown bot."""
    from gateway.config import Platform, load_gateway_config

    src, dst, tmp = homes
    _write(src, "profiles/work/config.yaml", "platforms: {API_SERVER: {enabled: true}}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    monkeypatch.setenv("HERMES_HOME", str(dst / "profiles/work"))
    assert load_gateway_config().platforms[Platform("api_server")].enabled


def test_a_bot_spelled_in_capitals_arrives_off_with_its_settings(homes, monkeypatch):
    """``Telegram:`` is the telegram block to the gateway: it is switched off in place, so its
    token survives instead of a second ``telegram`` block replacing it."""
    from gateway.config import Platform, load_gateway_config

    src, dst, tmp = homes
    _write(src, "profiles/work/config.yaml", "platforms: {Telegram: {enabled: true, token: work-token}}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    monkeypatch.setenv("HERMES_HOME", str(dst / "profiles/work"))
    bot = load_gateway_config().platforms[Platform("telegram")]
    assert not bot.enabled
    assert bot.token == "work-token"
