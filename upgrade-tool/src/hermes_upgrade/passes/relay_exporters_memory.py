"""Relay exporter conversion: no offline write; the H08 and H09 notices read .env as the release does."""

from collections.abc import Callable
from dataclasses import dataclass

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.lib.writers.dotenv import _defines, _lines
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine

SELECTOR = "HERMES_NEMO_RELAY_PLUGINS_TOML"
TOML = "relay-plugins.toml"
# Copied from hermes-agent v2026.9.21 hermes_cli/relay_plugin_cutover.py:13-26; changes: none (as v1.0.2).
LEGACY = frozenset({
    "HERMES_NEMO_RELAY_ATOF_ENABLED",
    "HERMES_NEMO_RELAY_ATOF_OUTPUT_DIRECTORY",
    "HERMES_NEMO_RELAY_ATOF_FILENAME",
    "HERMES_NEMO_RELAY_ATOF_MODE",
    "HERMES_NEMO_RELAY_ATIF_ENABLED",
    "HERMES_NEMO_RELAY_ATIF_OUTPUT_DIRECTORY",
    "HERMES_NEMO_RELAY_ATIF_FILENAME_TEMPLATE",
    "HERMES_NEMO_RELAY_ATIF_AGENT_NAME",
    "HERMES_NEMO_RELAY_ATIF_AGENT_VERSION",
    "HERMES_NEMO_RELAY_ATIF_EXPORT_TIMEOUT_S",
    "HERMES_NEMO_RELAY_ATIF_MODEL_NAME",
    "HERMES_NEMO_RELAY_ATIF_SUBAGENT_EXPORT_MODE",
})
MIGRATED = f"# migrated to {TOML}: "
# The writer's key match (`_env_line_defines_key`, v1.0.2:hermes_cli/config.py:142-146,2345-2364) is
# the same at every target of this pass (0.21.4..1.0.2; v2026.9.21:hermes_cli/config.py:202-206,
# 2533-2552). `dotenv._defines` takes a target for its eras (name strip from 0.21.0, Windows
# folding from 0.20.6); the first target of the span selects exactly the rule of the whole span.
_ERA = "0.21.4"


@dataclass(frozen=True, slots=True)
class Memory:
    """No member state: the conversion needs the deployed Relay validator."""


type State = PassState[Memory]


# Copied from hermes-agent v2026.9.21 hermes_cli/relay_plugin_migrate.py:43-44; changes: none
# (v1.0.2 is_truthy_value accepts the same dotenv strings).
def _truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


# Copied from hermes-agent v1.0.2 hermes_cli/config.py:2225-2235,2256-2259 (`_read_env_lines`) through
# the shared physical-line reader `dotenv._lines`: UTF-8-sig with replacement, universal newlines (only
# \n, \r and \r\n end a line, not str.splitlines' \v, \f or \x1c), sanitized lines. None where the
# release's `env_path.is_file()` is false or the read raises (the update hook is best-effort).
def env_lines(home: HomeView) -> list[str] | None:
    try:
        if not home.is_file(".env"):
            return None
        return _lines(home.read_bytes(".env"))[0]
    except (OSError, ValueError):  # ValueError: the overlay's symlink loop (ELOOP)
        return None


# Copied from hermes-agent v1.0.2 hermes_cli/relay_plugin_migrate.py:152-163; changes: takes the lines.
def _parse(lines: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.removeprefix("export ").partition("=")
        env[key.strip()] = value.strip().strip("'\"")
    return env


# Copied from hermes-agent v1.0.2 hermes_cli/relay_plugin_migrate.py:164-176; changes: a predicate.
# The eligibility parse is a plain dict: exact keys on every platform.
def eligible(lines: list[str]) -> bool:
    env = _parse(lines)
    legacy = any(env.get(name) is not None and str(env[name]).strip() for name in LEGACY)
    if not legacy or env.get(SELECTOR, "").strip():
        return False
    return any(_truthy(env.get(f"HERMES_NEMO_RELAY_{kind}_ENABLED")) for kind in ("ATIF", "ATOF"))


# Copied from hermes-agent v1.0.2 hermes_cli/relay_plugin_migrate.py:192-196 (`_env_line_defines_key`,
# config.py:142-146,2345-2364); changes: none. The one key-case function for this pass: the writer's
# own `dotenv._defines` (also used by `dotenv.relay`), which folds the name where the platform folds.
def defines_selector(line: str, *, fold_env_keys: bool) -> bool:
    return _defines(_ERA, line, SELECTOR, fold_env_keys)


# Original: H09 (PASSES.md section 4). A selector assignment the writer recognises suppresses the
# selector line the migration appends (v1.0.2:hermes_cli/relay_plugin_migrate.py:164-170,192-196):
# on the next explicit migration (eligible active lines; the exact-key parse saw no nonblank
# selector) or already (generated file and migrated lines beside a blank assignment). Only the last
# case asks for the file: the release reaches relay-plugins.toml after every .env test (:156-191).
def selector_suppressed(lines: list[str], *, toml: Callable[[], bool], fold_env_keys: bool) -> bool:
    assigned = [line for line in lines if defines_selector(line, fold_env_keys=fold_env_keys)]
    if not assigned:
        return False
    if eligible(lines):
        return True
    value = assigned[-1].strip().removeprefix("export ").partition("=")[2]
    blank = not value.strip().strip("'\"").strip()
    return blank and any(line.lstrip().startswith(MIGRATED) for line in lines) and toml()


# Original: whether a generated file is proven. A path the overlay cannot resolve (a link loop, a
# denied component) proves nothing: unknown for Relay, no H09, and no error for the release pair.
def _generated(home: HomeView) -> bool:
    try:
        return home.is_file(TOML)
    except (OSError, ValueError):
        return False


def blank_selector(home: HomeView, machine: Machine | None = None) -> bool:
    """H09 for this home, with the key-case rule of the machine the release runs on."""
    lines = env_lines(home)
    if lines is None:
        return False
    fold = (machine or Machine.current()).platform.fold_env_keys
    return selector_suppressed(lines, toml=lambda: _generated(home), fold_env_keys=fold)


# Original: H08 (PASSES.md section 4). The update's conversion is due for this home, but both writes
# wait for the deployed Relay validator (v1.0.2:hermes_cli/relay_plugin_migrate.py:177-197), which the
# tool does not have; `hermes migrate relay` and every later `hermes update` retry it (:232-244).
def deferred_conversion(home: HomeView) -> bool:
    lines = env_lines(home)
    return lines is not None and eligible(lines)
