"""Startup pre-sanitizer of the home's `.env` (0.20.0-1.0.2).

v2026.8.3 hermes_cli/env_loader.py:355-459, v2026.9.7 :240-308 and v1.0.2 :800-867 differ only in
comments, logging and the temporary-file helper; `_sanitize_env_lines` (v2026.8.3
hermes_cli/config.py:3723-3742, v1.0.2 :2225-2235) is the same transform throughout. The rewrite
is mkstemp (0600 less umask) + atomic_replace into the real file of a link. The byte transform is
lib.writers.dotenv.sanitize(startup=True) with lib.envfile.decode_input(repair=True).

Readers of the result: every later start's dotenv load (the same pre-sanitizer runs first, and
finds nothing left to do) and the config writers' `.env` editors.
"""

from hermes_upgrade.engine.api import EntryInfo, UpgradeError
from hermes_upgrade.lib.writers import Image, dotenv, since
from hermes_upgrade.passes.dotenv_start_memory import PATH, State

ROUTINE = "dotenv-repair-encoding"
SINCE = "0.20.0"
SOURCE = "v1.0.2 hermes_cli/env_loader.py:800-867"


# The image and preimage are returned together so a failed staged write can leave an earlier
# pass's work intact.
# Copied from hermes-agent v1.0.2 hermes_cli/env_loader.py:800-867; changes: image and preimage.
def _repair(state: State) -> tuple[EntryInfo, bytes, Image] | None:
    home = state.home
    if not home.is_file(PATH):
        return None
    raw = home.read_bytes(PATH)
    info = home.info(PATH)
    if info is None:
        return None
    mode = state.machine.created_mode(0o600)
    # Before mkstemp_beside (v0.21.6 utils.py), staging beside the link can trigger EXDEV.
    # The copyfile fallback overwrites the existing inode, retaining its mode.
    if not since(state.target, "0.21.6") and info.mode is not None and info.dev is not None:
        parent = home.info()
        if parent is not None and parent.dev is not None and parent.dev != info.dev:
            mode = info.mode
    image = dotenv.sanitize(
        state.target, raw, platform=state.machine.platform, startup=True, startup_mode=mode,
    )
    return (info, raw, image) if image is not None else None


# Original: the release skips unreadable files before sanitation.
def pending(work: None, state: State) -> bool:
    try:
        return _repair(state) is not None
    except UpgradeError:  # Engine safety checks are not release I/O failures.
        raise
    except Exception:
        return False


# A failed replacement is discarded, not the transaction: restoring a shared stage is outside the
# best-effort boundary.
# Copied from hermes-agent v1.0.2 hermes_cli/env_loader.py:848-867; changes: discard a failed write.
def run(work: None, state: State) -> None:
    home = state.home
    repair = None
    try:
        repair = _repair(state)
        if repair is None:
            return
        before, raw, image = repair
        home.write_bytes(PATH, image.data)
        if image.mode is not None:
            home.chmod(PATH, image.mode)
    except UpgradeError:
        raise
    except Exception:
        with state.suppressed(Exception, source=SOURCE):
            raise
    else:
        return

    # Original: a fresh stage has a new identity. Discarding an existing stage would also
    # discard the previous pass's seed or config edits. A failure before staging needs no undo.
    if repair is None:
        return
    after = home.info(PATH)
    if after is not None and (before.dev, before.ino) != (after.dev, after.ino):
        home.discard(PATH)
        after = home.info(PATH)  # a rewrite also gives an earlier pass's stage a new identity
    if after is not None:
        if before.mode is not None and after.mode != before.mode:
            home.chmod(PATH, before.mode)
        if home.read_bytes(PATH) != raw:
            home.write_bytes(PATH, raw)
