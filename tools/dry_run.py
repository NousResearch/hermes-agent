"""F2: opt-in dry-run for destructive commands and scripts (ported idea from
fix-storage's ``--dry-run`` flag, govijr/fix-storage @ c5911bb, MIT).

When enabled (config key ``dry_run_destructive: true`` or env
``HERMES_DRY_RUN_DESTRUCTIVE=1``), any terminal command or execute_code script
that matches the destructive patterns is REPORTED but NOT EXECUTED.

Per-item escape hatch (mirrors fix-storage's confirmation flow): prefix a
terminal command with ``HERMES_FORCE_RUN=1`` or put the marker comment
``# hermes-force-run`` in an execute_code script to run that one item for real.

Default is OFF: with no config and no env var nothing changes. The guard is
fail-open on internal errors UNLESS the env var explicitly enables it (the
feature is opt-in, so a broken config read must not silently block work).
"""

import logging
import os
import re

from tools.protected_paths import CODE_DESTRUCTIVE_RE, DESTRUCTIVE_VERB_RE

logger = logging.getLogger(__name__)

FORCE_ENV_VAR = "HERMES_FORCE_RUN"
FORCE_CODE_MARKER = "hermes-force-run"
ENV_ENABLE_VAR = "HERMES_DRY_RUN_DESTRUCTIVE"
CONFIG_KEY = "dry_run_destructive"

_TRUTHY = ("1", "true", "yes", "on")
_FALSY = ("0", "false", "no", "off")

_ENV_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(\S*)\s+")


def _env_flag(var: str) -> bool | None:
    raw = os.environ.get(var)
    if raw is None:
        return None
    val = raw.strip().lower()
    if val in _TRUTHY:
        return True
    if val in _FALSY:
        return False
    return None


def load_dry_run_enabled(config: dict | None) -> bool:
    """Effective dry-run flag: env var wins over the config dict; default False."""
    env_val = _env_flag(ENV_ENABLE_VAR)
    if env_val is not None:
        return env_val
    if isinstance(config, dict):
        val = config.get(CONFIG_KEY)
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in _TRUTHY:
                return True
            if low in _FALSY:
                return False
    return False


def split_force_prefix(command: str) -> tuple[str, bool]:
    """Split leading ``NAME=value`` assignments from a shell command.

    Returns ``(body, forced)``. ``forced`` is True when one of the leading
    assignments is ``HERMES_FORCE_RUN=1`` (any truthy value); in that case the
    assignments are stripped from the returned body. When not forced, the
    original command string is returned unchanged.
    """
    text = command.strip()
    forced = False
    probe = text
    while True:
        match = _ENV_ASSIGN_RE.match(probe)
        if not match:
            break
        if match.group(1) == FORCE_ENV_VAR and match.group(2).strip().lower() in _TRUTHY:
            forced = True
        probe = probe[match.end():]
    if forced:
        return probe, True
    return command, False


def is_destructive_command(command: str) -> bool:
    """True when the command contains a destructive verb (rm/del/format/dd/...)."""
    return bool(DESTRUCTIVE_VERB_RE.search(command))


def code_is_forced(code: str) -> bool:
    """True when the script carries the ``# hermes-force-run`` marker."""
    return FORCE_CODE_MARKER in code.lower()


def is_destructive_code(code: str) -> bool:
    """True when the script performs a destructive/write filesystem op."""
    return bool(CODE_DESTRUCTIVE_RE.search(code))


def dry_run_message(kind: str, target: str) -> str:
    return (
        f"DRY-RUN ({CONFIG_KEY} is on): {kind} NOT executed: {target}. "
        f"To run it for real, prefix the command with {FORCE_ENV_VAR}=1 "
        f"(terminal) or add the marker comment '# {FORCE_CODE_MARKER}' "
        f"(execute_code), or turn dry-run off ({CONFIG_KEY}: false in config.yaml "
        f"or {ENV_ENABLE_VAR}=0)."
    )
