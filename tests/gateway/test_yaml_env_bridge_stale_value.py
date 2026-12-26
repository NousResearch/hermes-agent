"""The YAML → env bridge must refresh its own leftovers on the next start (#react‑reactions).

A gateway started from the CLI hands its whole environment to the restart child, and
``DAEMON_STRIPPED_ENV`` carries no ``TELEGRAM_*`` names. So a value the bridge wrote from YAML once
— say the stock ``reactions: false`` — survives into the next process as a plain env var, where the
bridge used to skip ("env is set") and the reader saw env before YAML. Editing ``reactions: true``
then did nothing until the operator restarted from a shell outside the gateway.

The bridge now records what it wrote: a value equal to the marker is its own leftover and is
refreshed from YAML. Any other inherited process value loses to an explicit YAML key too (#110295);
only a ``.env`` or external-secret-source value still wins (#109032).
"""

from __future__ import annotations


import gateway.platforms._shared as shared
from gateway.platforms._shared import bridged_env_digest, bridged_env_marker, yaml_env_setter


def test_none_is_skipped(monkeypatch):
    monkeypatch.delenv("TELEGRAM_REACTIONS", raising=False)

    yaml_env_setter()("TELEGRAM_REACTIONS", None)

    assert "TELEGRAM_REACTIONS" not in shared.os.environ


# The 13 bridged names that grant access rather than change a preference (#144353).
AUTHORIZATION_ENV_NAMES = [
    "TELEGRAM_ALLOWED_USERS",
    "TELEGRAM_ALLOWED_CHATS",
    "TELEGRAM_GROUP_ALLOWED_USERS",
    "TELEGRAM_GROUP_ALLOWED_CHATS",
    "TELEGRAM_ALLOWED_TOPICS",
    "TELEGRAM_ALLOW_BOTS",
    "DISCORD_ALLOWED_USERS",
    "DISCORD_ALLOWED_ROLES",
    "DISCORD_ALLOW_ALL_USERS",
    "DISCORD_ALLOW_BOTS",
    "DISCORD_ALLOWED_CHANNELS",
    "DISCORD_IGNORED_CHANNELS",
    "DISCORD_NO_THREAD_CHANNELS",
]


def test_every_authorization_name_is_refreshed_by_the_real_adapter_hooks(monkeypatch):
    """Execute both hooks rather than infer their writes from source text."""
    from plugins.platforms.discord.adapter import _apply_yaml_config as discord_hook
    from plugins.platforms.telegram.adapter import _apply_yaml_config as telegram_hook

    for name in AUTHORIZATION_ENV_NAMES:
        monkeypatch.setenv(name, "111,222")
        monkeypatch.setenv(bridged_env_marker(name), bridged_env_digest("111,222"))
    telegram_hook({}, {
        "allow_from": ["111"], "allowed_chats": ["111"], "allowed_topics": ["111"],
        "group_allow_from": ["111"], "group_allowed_chats": ["111"], "allow_bots": False,
    })
    discord_hook({}, {
        "allow_from": ["111"], "allowed_roles": ["111"], "allow_all_users": False,
        "allow_bots": False, "allowed_channels": ["111"], "ignored_channels": ["111"],
        "no_thread_channels": ["111"],
    })

    for name in AUTHORIZATION_ENV_NAMES:
        expected = "false" if name.endswith(("ALLOW_BOTS", "ALLOW_ALL_USERS")) else "111"
        assert shared.os.environ[name] == expected
        assert shared.os.environ[bridged_env_marker(name)] == bridged_env_digest(expected)
