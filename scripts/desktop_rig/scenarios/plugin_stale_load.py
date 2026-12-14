"""Plugins tab: a same-version commit lands in an installed plugin while the agent runs the old code.

Per leg, in the leg's own home and with the leg's own ``hermes`` CLI:

1. ``hermes plugins install file://<origin>`` installs ``rig-probe`` v1.0.0 (a real git install) and
   ``hermes plugins install file://<held origin> --ref <first commit>`` holds ``rig-held`` on an older
   commit while its origin has a newer one. Both are switched on from their Plugins detail panes.
2. ``/rig-probe`` in a new chat answers from the code the agent loaded ("old").
3. A same-version commit (still v1.0.0, new code, new digest) lands in ``rig-probe``'s origin and is
   pulled into the installed checkout outside Hermes (``git pull``). The detail is opened again and
   ``/rig-probe`` asked again: the agent still runs "old".
4. ``rig-held``'s detail: a deliberately held pin is not flagged.
5. Legs that offer Reload from disk first meet a pending restart: the leg's source tree is moved to its
   parent commit under the running gateway (what ``hermes update`` leaves behind), and Reload from disk
   refuses with the restart it needs while the row stays stale. The tree is moved back.
6. Reload from disk again; ``/rig-probe`` then answers "new".

    just desktop-rig shoot scripts/desktop_rig/scenarios/plugin_stale_load.py --run <id> \\
        --expect "<head>.load_state_after_pull=stale" --expect "<head>.load_state_after_reload=current" \\
        --expect "<head>.answer_after_reload=new" --expect "<head>.held_badge=None" \\
        --expect "<head>.load_state_pending_restart=stale"
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path

NAME, HELD = "rig-probe", "rig-held"
CODE = ('ANSWER = "{answer}"\n\n\ndef register(ctx):\n'
        '    ctx.register_command("rig-probe", lambda raw="": f"rig-probe runs the {{ANSWER}} code",\n'
        '                         description="Say which code this agent runs")\n')
SWITCH = 'button[role="switch"][aria-label="{name}"]'
ROW = """(async () => {{
  const s = await import('/src/store/agent-plugins.ts')
  const row = s.$agentPlugins.get().find(r => r.name === '{name}')
  return row ? (row.{field} ?? 'absent') : 'no-row'
}})()"""
NOTICE = 'document.querySelector(\'[data-slot="plugin-load-state-notice"]\')?.innerText ?? null'
BADGE = 'document.querySelector(\'[data-slot="plugin-load-state-badge"]\')?.innerText ?? null'
ANSWER_RE = re.compile(r"rig-probe runs the (\w+) code")


def _leg_dir(leg) -> Path:
    return Path(leg.out_dir).parent / "legs" / leg.name


def _home(leg) -> Path:
    return _leg_dir(leg) / "home"


def _git(cwd: Path, *args: str) -> str:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(cwd), "GIT_AUTHOR_NAME": "rig", "GIT_AUTHOR_EMAIL": "rig@example.invalid",
           "GIT_COMMITTER_NAME": "rig", "GIT_COMMITTER_EMAIL": "rig@example.invalid", "GIT_CONFIG_NOSYSTEM": "1"}
    done = subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, timeout=60)
    return done.stdout.decode("utf-8", "replace").strip()


def _leg_row(leg) -> dict:
    state = json.loads((Path(leg.out_dir).parent / "state.json").read_text(encoding="utf-8-sig"))
    return next(r for r in state["legs"] if r["name"] == leg.name)


def _hermes(leg, *args: str) -> None:
    """The leg's own CLI against the leg's own home: what a user types in a terminal beside the app."""
    row = _leg_row(leg)
    home = _home(leg)
    env = {"HOME": str(home), "HERMES_HOME": str(home / ".hermes"), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8",
           "HERMES_DISABLE_LAZY_INSTALLS": "1"}
    subprocess.run([row["python"], "-m", "hermes_cli.main", *args], cwd=row["tree"], env=env, check=True,
                   capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)


def _origin(leg, name: str, version: str, code: str) -> Path:
    repo = _leg_dir(leg) / "origins" / name
    shutil.rmtree(repo, ignore_errors=True)
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _commit(repo, name, version, code, "first release")
    return repo


def _commit(repo: Path, name: str, version: str, code: str, message: str) -> str:
    (repo / "plugin.yaml").write_text(f"name: {name}\nversion: {version}\ndescription: Desktop rig probe.\n",
                                      encoding="utf-8")
    (repo / "__init__.py").write_text(code, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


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


def _open_detail(leg, name: str) -> None:
    leg.goto(f"/capabilities?tab=plugins&plugin={name}")
    try:
        leg.dismiss_first_run()
    except RuntimeError:  # a "Make it yours" card the rig cannot dismiss here does not cover the pane
        pass
    switch = SWITCH.format(name=name)
    leg.wait_for(f"!!document.querySelector('{switch}')", 60, f"{name} detail switch")
    time.sleep(1.5)


def _switch_on(leg, name: str) -> None:
    _open_detail(leg, name)
    switch = SWITCH.format(name=name)
    if leg.eval(f"document.querySelector('{switch}').getAttribute('aria-checked')") != "true":
        leg.eval(f"document.querySelector('{switch}').click()")
    leg.wait_for(f"document.querySelector('{switch}')?.getAttribute('aria-checked') === 'true'", 60, f"{name} on")
    leg.wait_for(f"{ROW.format(name=name, field='status')}.then(s => s === 'enabled')", 30, f"{name} listed on")


def _key(leg, key: str, code: str, vk: int) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk)


def ask(leg, shot: str | None = None) -> str:
    """``/rig-probe`` in a new chat: the plugin's command answers from the code the agent runs."""
    leg.goto("/")
    try:
        leg.dismiss_first_run()
    except RuntimeError:
        pass
    leg.wait_for("!!document.querySelector('[contenteditable=true]')", 60, "composer")
    leg.eval("document.querySelector('[contenteditable=true]').focus()")
    leg.cdp("Input.insertText", text="/rig-probe")
    time.sleep(0.8)
    _key(leg, "Escape", "Escape", 27)  # close the slash completions
    time.sleep(0.3)
    _key(leg, "Enter", "Enter", 13)
    leg.wait_for("document.body.innerText.includes('rig-probe runs the')", 90, "the plugin command's answer")
    time.sleep(1.5)
    if shot:
        leg.shot(shot)
    found = ANSWER_RE.findall(leg.eval("document.body.innerText"))
    return found[-1] if found else "none"


def setup(leg) -> None:
    """Fresh real installs of both probes (switched off, as an install leaves them)."""
    plugins = _home(leg) / ".hermes" / "plugins"
    for name in (NAME, HELD):
        shutil.rmtree(plugins / name, ignore_errors=True)
    meta = plugins / ".install-metadata.json"
    if meta.exists():
        data = json.loads(meta.read_text(encoding="utf-8-sig"))
        meta.write_text(json.dumps({k: v for k, v in data.items() if k not in (NAME, HELD)}), encoding="utf-8")
    probe = _origin(leg, NAME, "1.0.0", CODE.format(answer="old"))
    held = _origin(leg, HELD, "1.0.0", "def register(ctx):\n    pass\n")
    pinned = _git(held, "rev-parse", "HEAD")
    _commit(held, HELD, "1.1.0", "def register(ctx):\n    pass  # a newer release the user chose not to take\n",
            "newer release")
    _hermes(leg, "plugins", "install", f"file://{probe}", "--yes")
    _hermes(leg, "plugins", "install", f"file://{held}", "--ref", pinned, "--yes")
    _refetch(leg)


def run(leg):
    try:
        _run(leg)
    finally:
        # The market's featured card carries a "Make it yours" button the rig's first-run sweep would
        # click on the next shoot: leave the window on a new chat.
        leg.goto("/")


def _run(leg, *, fresh: bool = True):
    if fresh:
        setup(leg)
    _switch_on(leg, HELD)
    _switch_on(leg, NAME)
    time.sleep(2)
    leg.record("load_state_after_enable", leg.eval(ROW.format(name=NAME, field="load_state")))
    leg.shot("01-installed-and-on")
    leg.record("answer_before", ask(leg, "02-old-code-answers"))

    # A same-version commit lands and is pulled into the installed checkout outside Hermes.
    origin = _leg_dir(leg) / "origins" / NAME
    leg.record("pulled_commit", _commit(origin, NAME, "1.0.0", CODE.format(answer="new"), "same version, new code")[:8])
    _git(_home(leg) / ".hermes" / "plugins" / NAME, "pull", "-q", "--ff-only")
    _refetch(leg)
    _open_detail(leg, NAME)
    time.sleep(2)
    leg.record("load_state_after_pull", leg.eval(ROW.format(name=NAME, field="load_state")))
    leg.record("badge_after_pull", leg.eval(BADGE))
    leg.record("notice_after_pull", leg.eval(NOTICE))
    leg.shot("03-files-changed-on-disk")
    leg.record("answer_after_pull", ask(leg, "04-still-old-code"))

    _open_detail(leg, HELD)
    time.sleep(1.5)
    leg.record("held_pinned", leg.eval(ROW.format(name=HELD, field="pinned_sha")) not in ("absent", "no-row"))
    leg.record("held_load_state", leg.eval(ROW.format(name=HELD, field="load_state")))
    leg.record("held_badge", leg.eval(BADGE))
    leg.shot("05-held-pin-not-flagged")

    _open_detail(leg, NAME)
    if leg.eval(NOTICE) is None:
        leg.record("load_state_after_reload", "no-reload-action")
        return
    _pending_restart(leg)
    _open_detail(leg, NAME)
    leg.click("Reload from disk")
    leg.wait_for(f"{ROW.format(name=NAME, field='load_state')}.then(s => s !== 'stale')", 60, "row re-read after reload")
    time.sleep(1.5)
    leg.record("load_state_after_reload", leg.eval(ROW.format(name=NAME, field="load_state")))
    leg.record("notice_after_reload", leg.eval(NOTICE))
    leg.shot("07-reloaded")
    leg.record("answer_after_reload", ask(leg, "08-new-code-answers"))


def _pending_restart(leg) -> None:
    """Hermes's own code moves under the running gateway (the leg tree's HEAD goes to its parent commit,
    as an update leaves it): Reload from disk must refuse and name the restart, leaving the row stale."""
    tree = Path(_leg_row(leg)["tree"])
    if "desktop-rig" not in tree.parts:  # a path leg is someone's checkout: never move its HEAD
        leg.record("load_state_pending_restart", "skipped-path-leg")
        return
    booted = _git(tree, "rev-parse", "HEAD")
    _git(tree, "update-ref", "--no-deref", "HEAD", _git(tree, "rev-parse", "HEAD~1"))
    try:
        leg.click("Reload from disk")
        leg.wait_for("document.body.innerText.includes('restart it to load the plugin')", 60, "the restart refusal")
        time.sleep(1.5)
        leg.record("pending_restart_message", leg.eval(
            "document.body.innerText.split('\\n').find(l => l.includes('restart it to load the plugin')) ?? null"))
        leg.record("load_state_pending_restart", leg.eval(ROW.format(name=NAME, field="load_state")))
        leg.record("notice_pending_restart", leg.eval(NOTICE))
        leg.shot("06-pending-restart")
    finally:
        _git(tree, "update-ref", "--no-deref", "HEAD", booted)
