"""Dependent first-stamp work for a still absent config (normally handled before this pass)."""

import re
from pathlib import PurePosixPath, PureWindowsPath

from hermes_upgrade.lib import envfile
from hermes_upgrade.passes.plugin_defaults_memory import State

# v1.0.2 hermes_cli/config_migrations_browser.py:13-19
_BROWSER = {
    "AGENT_BROWSER_EXECUTABLE_PATH": "executable_path",
    "AGENT_BROWSER_PROFILE": "user_data_dir",
    "AGENT_BROWSER_ARGS": "chromium_args",
    "AGENT_BROWSER_HEADED": "headed",
    "AGENT_BROWSER_ENGINE": "engine",
}


# Original: PASS-BRIEF shared readers; only carry safe local bindings, never the effective admin value.
def local_values(state: State) -> dict:
    raw = state.home.read_bytes(".env") if state.home.is_file(".env") else b""
    try:
        lines = raw.decode("utf-8-sig").split("\n")
    except UnicodeError:
        return {}
    values = {}
    for binding in envfile.bindings(raw, state.target):
        start, end = binding.span
        refs = re.findall(r"\$\{([^}:]*)", binding.raw or "")
        if (
            start != end
            or start > len(lines)
            or any(c in lines[start - 1] for c in "\r\\#")
            or not isinstance(binding.resolved, str)
            or not all(k in values for k in refs)
        ):
            values.pop(binding.name, None)
        else:
            values[binding.name] = binding.resolved
    admin = state.machine.managed_file(".env") or b""
    for binding in envfile.bindings(admin, state.target):
        values.pop(binding.name, None)
        if state.machine.platform.fold_env_keys:
            values.pop(binding.name.upper(), None)
    return values


# v1.0.2 hermes_cli/config_migrations_browser.py:22-50,101-120. No launch cwd or executable inference.
# Copied from hermes-agent v1.0.2 hermes_cli/config_migrations_browser.py:53-67; changes: defer unsafe paths.
def browser_moves(state: State) -> dict | None:
    moves = {}
    env = state.extra.env
    if not any(env.get(k) for k in _BROWSER):
        return moves
    local = local_values(state)
    for name, key in _BROWSER.items():
        if not env.get(name):
            continue
        if name not in local or local[name] != env[name]:
            return None
        value = local[name].strip()
        if not value:
            continue
        if key == "chromium_args":
            value = [arg.strip() for arg in re.split(r"[,\n]", value) if arg.strip()]
        elif key == "headed":
            value = value.lower() in ("1", "true", "yes", "on")
        elif key == "engine":
            value = value.lower() if value.lower() in ("auto", "lightpanda", "chrome") else None
        else:
            path = PureWindowsPath if state.machine.family == "win32" else PurePosixPath
            expanded = state.machine.expand_user(value) if value.startswith("~") else value
            if not expanded or not path(expanded).is_absolute():
                return None
            if key == "executable_path":
                roots = state.machine.pm_store_roots() or ()
                if ".." not in path(expanded).parts and any(
                    path(expanded).is_relative_to(path(p)) for p in roots
                ):
                    continue
                return None
        if value:
            moves[key] = value
    return moves


# v1.0.0-2 config_defaults.py:2663/2660; left_core_migration/{migrate.py:130-139,rows.py:193-199,
# 256-284,feature_use.py:99-118}. Only non-Labs left_at row is Camofox; no stored browser section.
# Copied from hermes-agent v1.0.2 hermes_cli/config_version_stamp.py:86-110; changes: absent user file only.
def first_stamp(state: State) -> dict | None:
    if state.extra.raw is not None:
        return {}
    env = state.extra.env
    stamp = {"_config_version": 57}
    cdp = env.get("BROWSER_CDP_URL", "")
    camofox = env.get("CAMOFOX_URL", "")
    if camofox and (cdp is envfile.UNRESOLVED or camofox is envfile.UNRESOLVED):
        return None
    if camofox and not cdp.strip() and camofox.strip():
        stamp["_left_core_used"] = ["camofox"]
    browser = browser_moves(state)
    if browser is None:
        return None
    if browser:
        stamp["browser"] = browser
    return stamp
