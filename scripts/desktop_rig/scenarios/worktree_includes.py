"""New worktree dialog with a `.worktreeinclude` that lists safe, credential-like and missing inputs.

Builds a synthetic repo per leg (no personal data; the `.env` holds a dummy value), opens the
New worktree dialog through `$worktreeDialog` (the atom every entry point publishes to: the
shortcut, the coding rail kebab, the sidebar +), then drives the dialog with trusted input:
types the branch name, ticks (or not) the per-file checkbox, clicks "New worktree". Two passes:

* ``skip``: default dialog, nothing ticked -> `.env` must stay out of the new tree.
* ``approve``: `.env` ticked (head only; main has no checkbox) -> `.env` copied.

After each pass the files on disk are read back. Frames are captured every ~0.25 s into
``<run>/shots/<leg>-frames/`` for an MP4 of the whole flow.

    just desktop-rig shoot scripts/desktop_rig/scenarios/worktree_includes.py \\
        --expect "head.skip_env_copied=False" --expect "head.approve_env_copied=True" \\
        --expect "head.skip_local_cfg_copied=True" --expect "head.skip_tracked_kept=True" \\
        --expect "head.preview_missing=['fixtures/required.db']" \\
        --expect "head.skip_nested_env_reachable=False" --expect "head.approve_nested_env_reachable=False"
"""

import base64
import json
import subprocess
import tempfile
import time
from pathlib import Path


def _repo() -> Path:
    base = Path(tempfile.mkdtemp(prefix="rig-wt-includes-"))
    repo = base / "demo-repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", "-c", "user.email=rig@example.invalid", "-c", "user.name=rig", *args],
                       cwd=repo, check=True, capture_output=True, timeout=30)

    git("init", "-q", "-b", "main")
    (repo / "settings.json").write_text('{"tracked": true}\n', encoding="utf-8")
    (repo / ".gitignore").write_text("local.cfg\n.env\n.worktrees/\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    (repo / "settings.json").write_text('{"local edit": true}\n', encoding="utf-8")
    (repo / "local.cfg").write_text("x=1\n", encoding="utf-8")
    (repo / ".env").write_text("TOKEN=synthetic-not-a-secret\n", encoding="utf-8")
    (base / "outside.txt").write_text("outside the repo\n", encoding="utf-8")
    # A folder holding a listed secret, and an innocent-named alias of that folder: neither may
    # expose config/.env while its own box stays unchecked.
    (repo / "config").mkdir()
    (repo / "config" / ".env").write_text("TOKEN=synthetic-nested\n", encoding="utf-8")
    (repo / "config" / "app.json").write_text("{}\n", encoding="utf-8")
    (repo / "cfg").symlink_to("config")
    (repo / ".worktreeinclude").write_text(
        "local.cfg\n.env\nsettings.json\n../outside.txt\nconfig\ncfg\nconfig/.env\n"
        "fixtures/required.db\n?fixtures/optional.db\n",
        encoding="utf-8")
    return repo


class _Film:
    """Full-window frames at ~4 fps for an MP4 of the whole flow."""

    def __init__(self, leg):
        self.leg = leg
        self.dir = Path(leg.out_dir) / f"{leg.name}-frames"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n = len(list(self.dir.glob("*.png")))

    def roll(self, seconds: float) -> None:
        end = time.time() + seconds
        while True:
            data = self.leg.cdp("Page.captureScreenshot", format="png")["data"]
            (self.dir / f"{self.n:05d}.png").write_bytes(base64.b64decode(data))
            self.n += 1
            if time.time() >= end:
                return
            time.sleep(0.25)


def _pass(leg, film: _Film, repo: Path, branch: str, approve: bool) -> None:
    leg.eval(f"""(async () => {{ const p = await import('/src/store/projects.ts');
        p.$worktreeDialog.set({{ repoPath: {json.dumps(str(repo))} }}); return true }})()""")
    leg.wait_for("!!document.querySelector('[role=dialog] input')", 20, "worktree dialog")
    film.roll(1.0)
    leg.click(selector="[role=dialog] input")
    leg.cdp("Input.insertText", text=branch)
    time.sleep(1.5)  # preview IPC
    film.roll(1.0)
    leg.record(f"{branch}_preview", leg.eval(
        "[...document.querySelectorAll('[data-slot=worktree-include-preview] li')]"
        ".map(li => [li.dataset.includeAction, li.innerText.split('\\n')[0].trim()])"))
    leg.record("preview_missing", leg.eval(
        "(() => { const e = document.querySelector('[data-slot=worktree-include-missing]');"
        " return e ? (e.innerText.match(/fixtures\\/[\\w.]*\\w/g) || []) : [] })()"))
    leg.shot(f"{branch}-dialog")
    has_box = leg.eval("!!document.querySelector('[data-include-path=\".env\"]')")
    leg.record(f"{branch}_has_checkbox", has_box)
    if has_box:
        leg.record(f"{branch}_checkbox_default", leg.eval(
            "document.querySelector('[data-include-path=\".env\"]').dataset.state"))
    if approve and has_box:
        leg.click(selector='[data-include-path=".env"]')
        film.roll(1.0)
        leg.record(f"{branch}_checkbox_after_click", leg.eval(
            "document.querySelector('[data-include-path=\".env\"]').dataset.state"))
        leg.shot(f"{branch}-dialog-ticked")
    leg.click("New worktree")
    leg.wait_for("!document.querySelector('[role=dialog]')", 30, "dialog closed")
    film.roll(2.5)
    leg.shot(f"{branch}-created")
    wt = repo / ".worktrees" / branch
    leg.record(f"{branch}_worktree_exists", wt.is_dir())
    leg.record(f"{branch}_env_copied", (wt / ".env").exists())
    leg.record(f"{branch}_local_cfg_copied", (wt / "local.cfg").exists())
    leg.record(f"{branch}_tracked_kept",
               (wt / "settings.json").read_text(encoding="utf-8-sig") == '{"tracked": true}\n')
    leg.record(f"{branch}_traversal_blocked", not (repo / ".worktrees" / "outside.txt").exists())
    # Reachable through any placed folder or alias = the unchecked nested secret leaked.
    leg.record(f"{branch}_nested_env_reachable",
               any((wt / sub / ".env").exists() for sub in ("config", "cfg")))
    leg.record(f"{branch}_safe_folder_files",
               sorted(p.name for p in (wt / "config").glob("*")) if (wt / "config").exists() else [])


def run(leg):
    leg.goto("/")
    leg.dismiss_first_run()
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
    film = _Film(leg)
    repo = _repo()
    leg.record("repo", str(repo))
    film.roll(1.0)
    _pass(leg, film, repo, "skip", approve=False)
    time.sleep(3)
    _pass(leg, film, repo, "approve", approve=True)
