"""``reply_to_mode: off`` reaches the adapter as ``off`` however it was written.

YAML 1.1 reads a bare ``off`` as ``False`` and ``hermes config set ... off`` writes ``false``. The
single-profile env bridge maps that back to ``off``, but a multiplexed secondary profile skips the
bridge and reads ``PlatformConfig.reply_to_mode`` directly, so ``False`` fell to the adapters'
``or 'first'`` default and every reply kept quoting the user's message.
"""

from __future__ import annotations

import pytest

from agent.secret_scope import set_multiplex_active
from gateway.config import Platform, PlatformConfig, load_gateway_config
from hermes_cli import config as cli_config
from hermes_cli.plugins import discover_plugins


@pytest.fixture
def secondary(tmp_path, monkeypatch):
    launch = tmp_path / "launch"
    home = launch / "profiles" / "b2"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    discover_plugins()
    yield home
    set_multiplex_active(False)


def _load_in_scope(home):
    from gateway.run import _profile_runtime_scope
    set_multiplex_active(True)
    with _profile_runtime_scope(home, prepared_secret_scope={}):
        return load_gateway_config()


def test_config_set_off_disables_reply_threading_for_a_secondary_profile(secondary, monkeypatch):
    (secondary / "config.yaml").write_text("platforms:\n  telegram:\n    enabled: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(secondary))
    cli_config.set_config_value("platforms.telegram.reply_to_mode", "off")
    from plugins.platforms.telegram.adapter import TelegramAdapter

    cfg = _load_in_scope(secondary)

    pc = cfg.platforms[Platform.TELEGRAM]
    assert pc.reply_to_mode == "off"
    adapter = TelegramAdapter(pc)
    assert adapter._should_thread_reply("42", 0) is False


@pytest.mark.parametrize(("raw", "expected"), [
    (False, "off"), ("off", "off"), (" ALL ", "all"), ("first", "first"), (None, "first"),
    ("sometimes", "first"), (True, "first"),
])
def test_reply_to_mode_is_always_a_known_mode(raw, expected):
    data = {"enabled": True} if raw is None else {"enabled": True, "reply_to_mode": raw}
    assert PlatformConfig.from_dict(data).reply_to_mode == expected


@pytest.mark.parametrize("platform", ["telegram", "discord", "buzz"])
@pytest.mark.parametrize("block", [
    "  reply_to_mode: 'off'\n",
    "  reply_to_mode: off\n",  # YAML 1.1 reads a bare off as False
    "  extra:\n    reply_to_mode: 'off'\n",
])
def test_root_level_block_reply_to_mode_reaches_a_secondary_profile(secondary, platform, block):
    """#172731: a root-level ``<platform>:`` block only reached ``reply_to_mode`` through the env
    bridge, which a multiplexed secondary skips, so the secondary kept quoting every reply."""
    (secondary / "config.yaml").write_text(
        f"{platform}:\n  enabled: true\n{block}", encoding="utf-8")

    cfg = _load_in_scope(secondary)

    assert cfg.platforms[Platform(platform)].reply_to_mode == "off"


def test_root_level_block_reply_to_mode_beats_the_nested_one(secondary):
    """Same precedence as the launch profile, where the root block's env bridge overrides the nested value."""
    (secondary / "config.yaml").write_text(
        "platforms:\n  telegram:\n    reply_to_mode: all\n"
        "telegram:\n  enabled: true\n  reply_to_mode: 'off'\n", encoding="utf-8")

    cfg = _load_in_scope(secondary)

    assert cfg.platforms[Platform.TELEGRAM].reply_to_mode == "off"


def test_authored_nested_extra_still_beats_the_root_block(secondary):
    (secondary / "config.yaml").write_text(
        "platforms:\n  telegram:\n    extra:\n      reply_to_mode: all\n"
        "telegram:\n  enabled: true\n  reply_to_mode: 'off'\n", encoding="utf-8")

    cfg = _load_in_scope(secondary)

    assert cfg.platforms[Platform.TELEGRAM].reply_to_mode == "all"


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """The launch profile, whose hooks DO write ``TELEGRAM_REPLY_TO_MODE``; the env is restored after."""
    import os
    saved = dict(os.environ)
    for key in [k for k in os.environ if k.startswith("TELEGRAM_")]:
        monkeypatch.delenv(key)
    home = tmp_path / "launch"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    discover_plugins()
    yield home
    os.environ.clear()
    os.environ.update(saved)


@pytest.mark.parametrize(("root", "nested", "expected"), [
    ("sometimes", "all", "all"),  # an invalid root value never displaces a valid nested one
    ("' ALL '", "'off'", "off"),  # the env route does not strip, so the padded value is ignored
    ("'off'", "all", "off"),
])
@pytest.mark.parametrize("profile", ["launch", "secondary"])
def test_a_secondary_resolves_like_the_launch_profile(profile, root, nested, expected, request):
    """A secondary gets the typed value only where the launch profile's env route would apply it."""
    home = request.getfixturevalue(profile)
    (home / "config.yaml").write_text(
        f"platforms:\n  telegram:\n    reply_to_mode: {nested}\n"
        f"telegram:\n  enabled: true\n  reply_to_mode: {root}\n", encoding="utf-8")

    cfg = _load_in_scope(home) if profile == "secondary" else load_gateway_config()

    assert cfg.platforms[Platform.TELEGRAM].reply_to_mode == expected
