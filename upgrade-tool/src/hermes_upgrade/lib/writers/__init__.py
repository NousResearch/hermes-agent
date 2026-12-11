"""Release-specific file images for passes, not filesystem operations.

Use config.load/config.save for config.yaml (raw=True bypasses the full-save projection),
config.update for one dotted edit, config.profile for setup profile.yaml, config.backup for
an independent snapshot at a load boundary. jsonfiles names each JSON call site; give it
ordered, already projected rows and explicit clock strings, not source formatting. text holds
SOUL, skill manifest, markers, checkpoint and achievement copies; dotenv holds profile seeds,
line edits and sanitizers. Pair relay.relay_toml with dotenv.relay. See WRITERS.md for eligibility.

JSON by path: jobs/suggestions/pending for cron; sessions for the route mirror; gateway_seed
or gateway_intent for gateway_state. auth and corrupt_auth, anthropic, nous, oauth_clean, mcp
and pairing are separate credential stores. plugin_metadata and sync_state sort recursively.
Use append for cron JSONL and notice strings, schema_columns for ordered cache data, or
build_schema_columns to derive it from trusted target DDL. jsonfiles.load selects decoding.
Use skills_prompt and channel_directory for generated indexes, board for board.json,
preferences for UI preferences and gateway_connections for both desktop connection stores.
text.install_id needs the caller's UUID hex. Run config.sweep_backups before config.backup,
then stale_backups after a successful copy. A good snapshot follows a successful load,
including a reload between a migration edit and stamp advancement, not every save.

Text by path: soul (seed), upgrade_soul (stock replacement), remove_protocol (rung 41),
read_manifest/manifest (.bundled_manifest), multiplex_marker, outcome_marker, checkpoint_exclude,
achievement (text copy, not JSON). dotenv.profile takes optional root bytes; sanitize separates
startup repair from config sanitation, edit replaces first or removes all applicable bindings.

Call only on an actual write. Stage Image.data with Image.mode and any Image.siblings
(home-relative paths; resolve timestamp placeholders and deduplicate before staging).
Pass platform=POSIX or platform=WINDOWS to every image or mode producer. Resolve
Platform.current() once at the machine boundary, never in a writer. Pass actual old
POSIX bits (None for absent or unsupported), umask if not 022 and secure=False where
chmod is exempt. A None result means no write; Image.mode=None means stage the bytes
without setting permissions, including for siblings. It does NOT mean chmod 0666.
"""

import os
from dataclasses import dataclass
from enum import Enum

from hermes_upgrade import RELEASES


@dataclass(frozen=True, slots=True)
class Image:
    data: bytes
    mode: int | None
    siblings: tuple[tuple[str, Image], ...] = ()


def since(target: str, start: str) -> bool:
    return RELEASES.index(target) >= RELEASES.index(start)


@dataclass(frozen=True, slots=True)
class Platform:
    newline: str
    posix_modes: bool
    fold_env_keys: bool

    @staticmethod
    def current() -> Platform:
        return WINDOWS if os.name == "nt" else POSIX


POSIX = Platform("\n", True, False)
WINDOWS = Platform("\r\n", False, True)


class Stream(Enum):
    """True = text stream, newline=None; False = verbatim. Translate only new text, never a prefix.

    mkstemp descriptors wrapped by fdopen('w') still translate. Compact single-line JSON
    shows no visible translation even when written through a text stream.
    """

    # PyYAML v2026.8.3 utils.py:337, v2026.9.7 utils.py:189,275; profile v2026.9.24
    # hermes_cli/profiles.py:892. Ruamel v2026.9.24 utils.py:291,461-467; v0.21.6
    # utils.py:317,452-459; v1.0.2 utils/files.py:446,698-723 (StringIO then text).
    YAML = "yaml", True
    # v2026.8.3 cron/jobs.py:1084, gateway/session.py:1572, hermes_cli/auth.py:1267,
    # tools/mcp_oauth.py:411, gateway/pairing.py:388; v2026.9.7 agent/anthropic_credentials.py:92.
    # Shared atomic JSON/text: v2026.9.14 utils.py:237,311; v1.0.2 utils/files.py:446,479,510-523.
    # Also v1.0.2 cron/jobs.py:1569, persistence/sqlite/_schema.py:837 (one line),
    # hermes_cli/container_boot.py:189,347 and hermes_cli/kanban_db_boards.py:96-98.
    # v2026.8.3 cron/suggestions.py:97, tools/skills_sync_client.py:1002, agent/prompt_builder.py:1447,
    # gateway/channel_directory.py:209; v2026.8.13 hermes_state_schema.py:524; v2026.9.7 utils.py:189,223.
    # v2026.9.14 tools/skills_sync_client.py:287, cron/suggestions.py:76, hermes_cli/auth.py:703.
    # v1.0.2 cron/bot_chat_legacy.py:151, gateway/session_persistence.py:196,1149, gateway/pairing.py:290,
    # agent/anthropic_credentials.py:135, tools/mcp/auth/storage.py:251, agent/prompt_builder.py:1458,
    # gateway/channel_directory.py:170; under hermes_cli/: auth.py:773, auth_nous.py:688,
    # auth_oauth_grants.py:431, gateway_connections.py:151, ui_preferences.py:336-340, plugins_cmd_git.py:55.
    JSON = "json", True
    # v1.0.2 cron/jobs.py:1080 and hermes_cli/left_core_migration/notices.py:52, open('a').
    APPEND = "append", True
    # v2026.8.3 hermes_cli/config.py:3774,3934,4024; v1.0.2 hermes_cli/config.py:2304-2315,
    # hermes_cli/env_loader.py:855, hermes_cli/profiles.py:1500, relay_plugin_migrate.py:197.
    # Windows line-key folding: v2026.8.27 hermes_cli/config.py:242,4319; v1.0.2 :142,2345.
    # v0.23.5 hermes_cli/config.py:2432,2442,2583,2616 still defaults to newline=None.
    ENV = "env", True
    # v0.23.5 hermes_cli/env_loader.py:914 and v1.0.2 :912 explicitly pass newline="".
    BINDINGS = "bindings", False
    # v2026.9.21 hermes_cli/relay_plugin_migrate.py:201 and v1.0.2 :191 both pass str to write_text.
    TOML = "toml", True
    # v2026.8.3 hermes_cli/config.py:857; v1.0.2 hermes_cli/config.py:523,535.
    # Protocol removal: v2026.9.7 hermes_cli/config_migrations.py:534; v1.0.2 :626.
    SOUL = "soul", True
    # v2026.8.3 tools/skills_sync.py:184; v1.0.2 tools/skills_sync.py:168,
    # hermes_cli/install_identity.py:81, gateway_multiplex_mode.py:216, left_core_migration/migrate.py:365,
    # agent/checkpoints/manager.py:659, plugins/hermes-achievements/dashboard/plugin_api.py:170.
    # v2026.8.18 hermes_cli/web_server.py:3367; v2026.9.7 tools/skills_sync.py:132;
    # v0.23.0 tools/checkpoint_manager.py:670.
    TEXT = "text", True
    # copy2/replace: v2026.8.3 hermes_cli/profiles.py:1264; v1.0.2 hermes_cli/config_backups.py:77,
    # auth.py:739, ui_preferences.py:336, gateway_connections.py:150. No decoding even on Windows.
    COPY = "copy", False

    def __init__(self, label: str, translate: bool):
        self.translate = translate

    def image(
        self, system: Platform, content: str | bytes, mode: int | None, *, prefix=b"", siblings=()
    ) -> Image:
        if self.translate:
            if not isinstance(content, str):
                raise TypeError("text writer requires logical text")
            content = content.replace("\n", system.newline)
        data = content.encode() if isinstance(content, str) else content
        return Image(prefix + data, mode if system.posix_modes else None, siblings)


def direct_mode(old: int | None, umask: int, *, platform: Platform) -> int | None:
    if not platform.posix_modes:
        return None
    return old if old is not None else 0o666 & ~umask


# Copied from hermes-agent v2026.9.14 utils.py:216-235; changes: model final permissions without I/O.
def atomic_mode(
    target: str,
    old: int | None = None,
    *,
    platform: Platform,
    preserve: bool = False,
    mode: int | None = None,
    umask: int = 0o022,
) -> int | None:
    # v1.0.2 utils/files.py:110-141,425-453 guards ownership, umask and fchmod. Post-replace chmod
    # controls read-only on Windows, not POSIX bits. Same limitation for direct chmod (v2026.8.3
    # hermes_cli/profiles.py:1272) and non-exempt hardening (v1.0.2 hermes_cli/config_backend.py:202-210).
    if not platform.posix_modes:
        return None
    if mode is not None:
        return mode
    if old is not None and preserve:
        return old
    if old is None and since(target, "0.21.3"):
        return direct_mode(None, umask, platform=platform)
    return 0o600 & ~umask
