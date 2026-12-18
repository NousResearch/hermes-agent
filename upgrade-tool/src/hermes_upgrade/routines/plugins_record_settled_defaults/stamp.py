"""Dependent first-stamp work for a still absent config (normally handled before this pass)."""

from hermes_upgrade.lib import envfile
from hermes_upgrade.passes.browser_env import local_values, moves
from hermes_upgrade.passes.plugin_defaults_memory import State


# Original: the plugin-defaults first stamp's browser moves (env: the effective environment).
def browser_moves(state: State) -> dict | None:
    return moves(state.extra.env, local_values(state.home, state.machine, state.target), state.machine)


# v1.0.0-2 config_defaults.py:2663/2660; left_core_migration/{migrate.py:130-139,rows.py:193-199,
# 256-284,feature_use.py:99-118}. Only non-Labs left_at row is Camofox; no stored browser section.
# A stamp that cannot be decided offline returns its report: C55 (unresolved Camofox/CDP use) or C52
# (a browser value that cannot be carried), so the caller reports instead of creating the file.
# Copied from hermes-agent v1.0.2 hermes_cli/config_version_stamp.py:86-110; changes: absent user file only.
def first_stamp(state: State) -> dict | str:
    if state.extra.raw is not None:
        return {}
    env = state.extra.env
    stamp = {"_config_version": 57}
    cdp = env.get("BROWSER_CDP_URL", "")
    camofox = env.get("CAMOFOX_URL", "")
    if camofox and (cdp is envfile.UNRESOLVED or camofox is envfile.UNRESOLVED):
        return "C55: config.yaml not created: browser use is unresolved; no default plugins recorded."
    if camofox and not cdp.strip() and camofox.strip():
        stamp["_left_core_used"] = ["camofox"]
    try:
        browser = browser_moves(state)
    except OSError:
        return "C52: config.yaml not created: .env cannot be read; no default plugins recorded."
    if browser is None:
        return "C52: config.yaml not created: browser settings cannot be carried; no defaults recorded."
    if browser:
        stamp["browser"] = browser
    return stamp
