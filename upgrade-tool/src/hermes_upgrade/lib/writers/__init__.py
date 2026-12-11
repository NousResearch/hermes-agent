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
None means no write. Modes are POSIX bits; pass the actual old mode (None for absent),
umask if not 022 and secure=False where chmod is exempt. Text uses host line endings.
"""

import os
from dataclasses import dataclass

from hermes_upgrade import RELEASES


@dataclass(frozen=True, slots=True)
class Image:
    data: bytes
    mode: int
    siblings: tuple[tuple[str, Image], ...] = ()


def since(target: str, start: str) -> bool:
    return RELEASES.index(target) >= RELEASES.index(start)


def encode(text: str) -> bytes:
    return text.replace("\n", os.linesep).encode()


def direct_mode(old: int | None, umask: int) -> int:
    return old if old is not None else 0o666 & ~umask


# Copied from hermes-agent v2026.9.14 utils.py:216-235; changes: model final permissions without I/O.
def atomic_mode(
    target: str,
    old: int | None = None,
    *,
    preserve: bool = False,
    mode: int | None = None,
    umask: int = 0o022,
) -> int:
    if mode is not None:
        return mode
    if old is not None and preserve:
        return old
    if old is None and since(target, "0.21.3"):
        return direct_mode(None, umask)
    return 0o600 & ~umask
