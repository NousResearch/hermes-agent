"""Browser migrations. Config step 51 -> 52 (registered in ``hermes_cli.config_migrations.MIGRATIONS``): agent-browser and the
built-in browser_* tools left Hermes, so ``browser.backend`` / ``browser.extension_control`` go and the
AGENT_BROWSER_* settings a home's .env gave agent-browser move to the ``browser.*`` keys the launcher reads."""

from __future__ import annotations

import os
import re
from typing import Any


# AGENT_BROWSER_* (read by agent-browser, which left Hermes) -> the browser.* key Hermes reads now.
_AGENT_BROWSER_ENV_KEYS = (
    ("AGENT_BROWSER_EXECUTABLE_PATH", "executable_path"),
    ("AGENT_BROWSER_PROFILE", "user_data_dir"),
    ("AGENT_BROWSER_ARGS", "chromium_args"),
    ("AGENT_BROWSER_HEADED", "headed"),
    ("AGENT_BROWSER_ENGINE", "engine"),
)


def _normalize_agent_browser_env(values: dict[str, str]) -> dict[str, str]:
    found = {}
    for name, _key in _AGENT_BROWSER_ENV_KEYS:
        raw = values.get(name)
        value = "" if raw is None else str(raw).strip()
        if value:
            found[name] = value
    return found


def _agent_browser_env(home) -> dict[str, str]:
    """AGENT_BROWSER_* as *home* set them: its dotenv layers, then the process env for the launch home
    only (a served profile's env is the launch profile's, not its own)."""
    from hermes_cli.env_loader import resolve_home_dotenv
    from hermes_constants import get_routing_process_hermes_home, hermes_home_key

    dotenv = resolve_home_dotenv(home)
    launch = hermes_home_key(home) == hermes_home_key(get_routing_process_hermes_home())
    merged = {
        name: (dotenv.get(name) or (os.environ.get(name) if launch else None) or "")
        for name, _key in _AGENT_BROWSER_ENV_KEYS
    }
    return _normalize_agent_browser_env(merged)


def _inside_pm_store(value: str) -> bool:
    """pm (and the Docker image, from pm) exported its own Chromium as AGENT_BROWSER_EXECUTABLE_PATH:
    that is the default now, and a copied versioned store path would break at the next Chromium bump."""
    from pathlib import Path

    from pm import paths

    try:
        resolved = Path(value).expanduser().resolve()
        roots = {paths.store_root().resolve(), paths.writable_store_root().resolve()}
    except (OSError, RuntimeError):
        return False
    return any(resolved.is_relative_to(root) for root in roots)


def _browser_value_from_env(key: str, value: str) -> Any:
    """The ``browser.<key>`` value an AGENT_BROWSER_* value meant, or None when it carries nothing."""
    if key == "chromium_args":
        return [arg.strip() for arg in re.split(r"[,\n]", value) if arg.strip()] or None
    if key == "headed":
        return True if value.lower() in ("1", "true", "yes", "on") else None
    if key == "engine":
        return value.lower() if value.lower() in ("auto", "lightpanda", "chrome") else None
    if key == "executable_path" and _inside_pm_store(value):
        return None
    if key == "user_data_dir" and not os.path.isabs(os.path.expanduser(value)):
        # agent-browser inherited Hermes's cwd and resolved a relative profile there; browser.user_data_dir
        # anchors relative paths at HERMES_HOME, so pin the directory the logins are in now.
        return os.path.abspath(os.path.expanduser(value))
    return value


def _config_decided(key: str, current: Any) -> bool:
    """``browser.<key>`` already won over its AGENT_BROWSER_* var, as core resolved them: ``engine: auto``
    deferred to AGENT_BROWSER_ENGINE and ``headed`` was config OR env, so those defaults (core's `hermes
    tools` Local Browser row wrote ``engine: auto``; old saves materialised both) do not block the move."""
    if key == "engine":
        return str(current or "").strip().lower() not in ("", "auto")
    if key == "headed":
        return current is not None and str(current).strip().lower() in ("true", "1", "yes")
    return current not in (None, "", [])


# browser.backend chose Browser Use mode (browser_exec) or the built-in browser_* tools; any value but
# ``browser-use`` meant the built-in tools, on whatever browser the value named.
_BACKEND_REASONS = {
    "browser-use": "browser_exec (Browser Use mode) is the only browser now",
    "agent-browser": "agent-browser left Hermes; browser_exec is the browser now",
    "camofox": "Camofox is now the camofox plugin (`hermes plugins install camofox`)",
    "local": "browser_exec launches Hermes's packaged Chromium itself (browser.cloud_provider: local)",
    **dict.fromkeys(("browserbase", "firecrawl", "nous"),
                    "a cloud browser is chosen with browser.cloud_provider (`hermes tools` → Browser Automation)"),
}


def _backend_removed_note(backend: Any) -> str:
    value = "" if backend is None or isinstance(backend, bool) else str(backend).strip()
    if not value:
        return "removed browser.backend (unset)"
    reason = _BACKEND_REASONS.get(value.lower(), "browser_exec is the only browser now")
    return f"removed browser.backend: {value} — {reason}"


def move_agent_browser_env(
    home, browser: dict, *, env_values: dict[str, str] | None = None,
    preserve_keys: set[tuple[str, ...]] | None = None,
) -> tuple[list[str], list[str]]:
    """Move *home*'s AGENT_BROWSER_* settings into *browser* (its raw ``browser:`` section), never over a
    value that already won over them (:func:`_config_decided`). Returns the ``NAME → browser.key`` moves and
    the notes for a relative profile pinned to an absolute directory, which the user must read."""
    moved, pinned = [], []
    source = _agent_browser_env(home) if env_values is None else _normalize_agent_browser_env(env_values)
    for name, value in source.items():
        key = dict(_AGENT_BROWSER_ENV_KEYS)[name]
        # A fresh pick wins even at the default; old materialised defaults still defer to the env.
        if (preserve_keys and ("browser", key) in preserve_keys) or _config_decided(key, browser.get(key)):
            continue
        new = _browser_value_from_env(key, value)
        if new is None:
            continue
        browser[key] = new
        moved.append(f"{name} → browser.{key}")
        if key == "user_data_dir" and new != value:
            # Resolved against this process's cwd, which need not be where Hermes ran before.
            pinned.append(f"pinned browser.user_data_dir to {new}: {name}={value} was relative to the directory "
                          f"Hermes ran in; check that the browser logins are there")
    return moved, pinned


def agent_browser_env_pending() -> bool:
    """The active home's config.yaml would still take AGENT_BROWSER_* settings from its .env (the v52 move)."""
    from pathlib import Path

    from hermes_cli.config import read_raw_config
    from hermes_constants import get_hermes_home

    config = read_raw_config()
    browser = config.get("browser") if isinstance(config.get("browser"), dict) else {}
    return bool(move_agent_browser_env(Path(get_hermes_home()), dict(browser))[0])


def adopt_agent_browser_env(
    home, config: dict, *, pinned_out: list[str] | None = None,
    preserve_keys: set[tuple[str, ...]] | None = None,
) -> list[str]:
    """*config* is about to give *home* its first ``_config_version`` outside a config step, so the v52 step
    will never move this home's AGENT_BROWSER_* settings: move them into *config* now. Once only, because
    every later write carries the stamp. Returns the moves; a pinned profile becomes a startup notice."""
    browser = config.get("browser") if isinstance(config.get("browser"), dict) else {}
    moved, pinned = move_agent_browser_env(home, browser, preserve_keys=preserve_keys)
    if moved:
        config["browser"] = browser
    if pinned:
        formatted = [f"{note[0].upper()}{note[1:]}." for note in pinned]
        if pinned_out is not None:
            pinned_out.extend(formatted)
        else:
            from pathlib import Path

            from hermes_cli.left_core_migration import defer_startup_notice
            for note in formatted:
                defer_startup_notice(note, home=Path(home))
    return moved


def migrate_to_52(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 51 -> 52: agent-browser and the built-in browser_* tools left Hermes; browser_exec is the only
    # browser. `browser.backend` chose between the two, so it is dropped (an `off`, the opt-out of
    # browser_exec, gets a notice saying how to turn browsing off now). The AGENT_BROWSER_* settings
    # this home's .env gave agent-browser move to the browser.* keys the launcher reads, never over
    # a value that already won over them (:func:`_config_decided`). .env itself is left alone. Camofox left core in the same release: a home
    # running it is recorded now, from its pre-v52 files, so its left-core row converts it later
    # while a newer home that installs the camofox plugin itself keeps browser_exec. The
    # browser-extension control lane dispatched to the removed tools, so its key goes too.
    from pathlib import Path

    from hermes_cli.config_migrations import _PLAN_INPUTS, _keep, _print
    from hermes_cli.left_core_migration import record_core_use
    from hermes_constants import get_hermes_home

    plan_inputs = _PLAN_INPUTS.get()
    browser = config.get("browser")
    if not isinstance(browser, dict):
        browser = {}
    # notices: what the user must read even when nothing prints this migration (boot runs it quietly).
    added, messages, notices = [], [], []
    if "backend" in browser:
        backend = browser.pop("backend")
        # YAML 1.1 reads an unquoted `off` as False; core treated that as off too.
        if backend is False or (isinstance(backend, str) and backend.strip().lower() == "off"):
            # config_added is what `hermes update` re-surfaces on its quiet path, so the notice rides in it.
            note = ("removed browser.backend: off — the built-in browser tools are gone and browser_exec is the "
                    "browser now; to turn browsing off, disable the `browser` toolset in `hermes tools`")
            added.append(note)
            messages.append(f"  ✓ {note[0].upper()}{note[1:]}.")
            notices.append(f"{note[0].upper()}{note[1:]}.")
        else:
            added.append(_backend_removed_note(backend))
    if "extension_control" in browser:
        browser.pop("extension_control")
        added.append("removed browser.extension_control")
    if plan_inputs is not None:
        moved, pinned = move_agent_browser_env(None, browser, env_values=dict(plan_inputs.agent_browser_env))
        used = False
    else:
        home = Path(get_hermes_home())
        moved, pinned = move_agent_browser_env(home, browser)
        used = record_core_use(home, config, 52)
    for note in pinned:
        added.append(note)
        messages.append(f"  ✓ {note[0].upper()}{note[1:]}.")
        notices.append(f"{note[0].upper()}{note[1:]}.")
    if moved:
        added.append(f"browser: {', '.join(moved)}")
        messages.append(f"  ✓ Moved agent-browser settings from .env to config.yaml: {', '.join(moved)}")
    if not added and not used:
        return
    _keep()
    if added:
        config["browser"] = browser
    results["config_added"].extend(added)
    results.setdefault("notices", []).extend(notices)
    if not quiet:
        for message in messages:
            _print(message)


def vault_split_pending(config: dict[str, Any]) -> bool:
    from hermes_cli.config_version_stamp import _coerce_config_version

    return _coerce_config_version(config.get("_config_version")) < 70 and config.get("_browser_vault_split") is not True


def _with_vault(raw: Any, names: list[str]) -> list[str] | str:
    """Keep templated string lists as strings so ordinary saves can restore their references."""
    import json

    updated = [*names, "browser-vault"]
    return json.dumps(updated) if isinstance(raw, str) and "${" in raw else updated


def inherit_browser_disable(raw: dict, expanded: dict) -> None:
    """Only a legacy, environment-managed disable follows the browser choice at read time."""
    if not raw.get("_browser_vault_legacy_ref"):
        return
    from agent.skill_utils import parse_config_string_list

    agent = expanded.get("agent")
    if not isinstance(agent, dict):
        return
    value = agent.get("disabled_toolsets")
    disabled = parse_config_string_list(value)
    blocked = {name.strip() for name in disabled}
    if "browser" in blocked and "browser-vault" not in blocked:
        import json
        names = [*disabled, "browser-vault"]
        agent["disabled_toolsets"] = json.dumps(names) if isinstance(value, str) else names


def preserve_browser_disable_ref(on_disk: dict, to_write: dict) -> None:
    """Do not turn a disable inherited at read time into a permanent choice on save."""
    if not to_write.get("_browser_vault_legacy_ref"):
        return
    prior, agent = on_disk.get("agent"), to_write.get("agent")
    if not isinstance(prior, dict) or not isinstance(agent, dict):
        return
    raw = prior.get("disabled_toolsets")
    if isinstance(raw, list) and agent.get("disabled_toolsets") == [*raw, "browser-vault"]:
        agent["disabled_toolsets"] = raw


def split_browser_vault(config: dict[str, Any], *, converting: bool = False, first_stamp: bool = False) -> bool:
    """Preserve the old browser membership once, before Camofox can replace the selection.

    A pre-v70 Camofox conversion wrote the same browser disable a user could have set
    later. Without evidence of a separate choice, keep that ambiguous disable in force.
    """
    if not first_stamp and not vault_split_pending(config):
        return False

    from agent.skill_utils import parse_config_string_list
    from hermes_cli.toolset_validation import parse_platform_toolsets_value

    agent = config.get("agent")
    disabled = parse_config_string_list(agent.get("disabled_toolsets")) if isinstance(agent, dict) else []
    blocked = {name.strip() for name in disabled}
    if "browser-vault" in blocked:
        return False

    saved = config.get("platform_toolsets")
    selections = saved if isinstance(saved, dict) else {}
    known = config.get("known_builtin_toolsets")
    offered = known if isinstance(known, dict) else {}
    changed = False
    for platform, raw in selections.items():
        selection = parse_platform_toolsets_value(raw)
        if selection is None:
            continue
        if "browser-vault" in selection:
            continue
        seen = parse_platform_toolsets_value(offered.get(platform))
        if "browser" not in selection or (seen and "browser-vault" in seen):
            continue
        selections[platform] = _with_vault(raw, selection)
        if seen is not None:
            offered[platform] = _with_vault(offered[platform], seen)
        changed = True
    if any("${" in name for name in blocked):
        # A reference may stand for the whole list. Keep the original value
        # intact and carry the old relationship across the version bump.
        config["_browser_vault_legacy_ref"] = True
        changed = True
    elif isinstance(agent, dict) and "browser" in blocked:
        agent["disabled_toolsets"] = [*disabled, "browser-vault"]
        changed = True
    elif converting:
        # Startup conversion may precede the config ladder. Tell v70 that the
        # upcoming CDP disable is automatic; it consumes this marker once.
        config["_browser_vault_split"] = True
    return changed
