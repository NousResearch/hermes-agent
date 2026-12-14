"""Plugins tab: a plugin whose files changed after the agent loaded it.

Installs a user plugin ``rig-probe`` (v1.0.0) into the leg's own home, turns it on from its
Plugins detail pane (the gateway loads it), then rewrites its code on disk at the SAME version (a
same-version commit or an in-place edit) and opens the detail again. Main shows nothing; the head
names the running and on-disk revisions and offers Reload from disk, which this scenario clicks on
legs that have it, recording the row's ``load_state`` before and after:

    just desktop-rig shoot scripts/desktop_rig/scenarios/plugin_stale_load.py --run <id> \\
        --expect "<head>.load_state_after_edit=stale" --expect "<head>.load_state_after_reload=current"
"""

from __future__ import annotations

import time
from pathlib import Path

NAME = "rig-probe"
DETAIL = f"/capabilities?tab=plugins&plugin={NAME}"
CODE = 'ANSWER = "{answer}"\n\n\ndef register(ctx):\n    pass\n'
SWITCH = f'button[role="switch"][aria-label="{NAME}"]'
ROW_STATE = f"""(async () => {{
  const s = await import('/src/store/agent-plugins.ts')
  const row = s.$agentPlugins.get().find(r => r.name === '{NAME}')
  return row ? (row.load_state ?? 'absent') : 'no-row'
}})()"""
NOTICE = 'document.querySelector(\'[data-slot="plugin-load-state-notice"]\')?.innerText ?? null'
BADGE = 'document.querySelector(\'[data-slot="plugin-load-state-badge"]\')?.innerText ?? null'


def _plugin_dir(leg) -> Path:
    return Path(leg.out_dir).parent / "legs" / leg.name / "home" / ".hermes" / "plugins" / NAME


def _write(leg, answer: str) -> None:
    plugin = _plugin_dir(leg)
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text(
        f"name: {NAME}\nversion: 1.0.0\ndescription: Stale-load probe plugin for the desktop rig.\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(CODE.format(answer=answer), encoding="utf-8")


def _refetch(leg) -> None:
    """Reload the renderer, so the Plugins list is read from the backend again (the page keeps its list
    while it stays mounted)."""
    leg.eval("window.__rigMarker = 1")
    leg.cdp("Page.reload", ignoreCache=True)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            if leg.eval("window.__rigMarker === undefined"):
                break
        except RuntimeError:  # the old context is gone mid-reload
            pass
        time.sleep(0.5)
    leg.assert_redesign_shell(timeout=120)
    time.sleep(4)  # the boot splash still covers the rendered shell for a moment
    leg.dismiss_first_run()


def _open_detail(leg) -> None:
    leg.goto(DETAIL)
    try:
        leg.dismiss_first_run()
    except RuntimeError:  # a "Make it yours" card the rig cannot dismiss here does not cover the pane
        pass
    leg.wait_for(f"!!document.querySelector('{SWITCH}')", 60, "rig-probe detail switch")
    time.sleep(1.5)


def run(leg):
    try:
        _run(leg)
    finally:
        # The market's featured card carries a "Make it yours" button the rig's first-run sweep would
        # click on the next shoot: leave the window on a new chat.
        leg.goto("/")


def setup(leg):
    """A fresh install of v1 on disk, listed (switched off, as an install leaves it)."""
    _write(leg, "old")
    _refetch(leg)


def _run(leg, *, fresh: bool = True):
    if fresh:
        setup(leg)
    _open_detail(leg)
    if leg.eval(f"document.querySelector('{SWITCH}').getAttribute('aria-checked')") != "true":
        leg.eval(f"document.querySelector('{SWITCH}').click()")
    leg.wait_for(f"document.querySelector('{SWITCH}')?.getAttribute('aria-checked') === 'true'", 60, "enabled")
    leg.wait_for(f"{ROW_STATE}.then(s => s !== 'no-row')", 30, "row listed")
    time.sleep(2)
    leg.record("load_state_after_enable", leg.eval(ROW_STATE))
    leg.shot("01-enabled")

    _write(leg, "new")  # same version 1.0.0: what a same-version commit or an in-place edit does
    _refetch(leg)
    _open_detail(leg)
    time.sleep(2)
    leg.record("load_state_after_edit", leg.eval(ROW_STATE))
    leg.record("badge_after_edit", leg.eval(BADGE))
    leg.record("notice_after_edit", leg.eval(NOTICE))
    leg.shot("02-files-changed-on-disk")

    if leg.eval(NOTICE) is None:
        leg.record("load_state_after_reload", "no-reload-action")
        return
    leg.click("Reload from disk")
    leg.wait_for(f"{ROW_STATE}.then(s => s !== 'stale')", 60, "row re-read after reload")
    time.sleep(1.5)
    leg.record("load_state_after_reload", leg.eval(ROW_STATE))
    leg.record("notice_after_reload", leg.eval(NOTICE))
    leg.shot("03-reloaded")
