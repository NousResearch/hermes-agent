"""Worktree hand-off edge cases in native Desktop: folder replaced by a file, a failed move back,
a busy chat, and a seed that conflicts with its base.

Builds ``~/code/demo-app`` in the leg's fake home. Branch ``fix-login`` (worktree
``.worktrees/fix-login``) replaces the tracked folder ``config/`` with a file ``config`` and has
uncommitted edits. Then:

1. moves the work to the main checkout (``folder-preview``, ``folder-moved``) and reads the file
   back from both checkouts;
2. makes the worktree read-only and moves the work back: the move fails and is undone
   (``back-failed``); both checkouts and the chat folder are read back unchanged;
3. sends a message the fake model holds (``[[hold:N]]``) and opens the workspace menu while
   that turn runs (``busy``): Move work back is disabled and clicking it opens nothing;
4. opens New worktree on a base whose README conflicts with the checked edits (``seed-conflict``):
   no worktree folder and no branch are left, and the source edits are untouched.

``RIG_RECORDER_DIR=<dir holding rig_recorder.py>`` records the whole leg continuously; frames
land in ``<run>/shots/<leg>-video/``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import worktree_handoff as base

git, status, branch, write = base.git, base.status, base.branch, base.write


def fixture(home: Path) -> tuple[Path, Path]:
    main = home / "code" / "demo-app"
    base.shutil.rmtree(main, ignore_errors=True)
    main.mkdir(parents=True)
    git(main, "init", "-q", "-b", "main")
    write(main / ".gitignore", ".env\n")
    write(main / "README.md", "# demo-app\n\nA tiny sign-in demo.\n")
    write(main / "config" / "app.json", '{ "name": "demo-app" }\n')
    write(main / "config" / "db.json", '{ "url": "sqlite://demo.db" }\n')
    git(main, "add", ".")
    git(main, "commit", "-qm", "init")
    wt = main / ".worktrees" / "fix-login"
    git(main, "worktree", "add", "-q", "-b", "fix-login", str(wt))
    git(wt, "rm", "-rq", "config")
    write(wt / "config", "name=demo-app\ndb=sqlite://demo.db\n")
    git(wt, "add", "config")
    git(wt, "commit", "-qm", "flatten config into one file")
    write(wt / "README.md", "# demo-app\n\nConfig now lives in one file.\n")
    write(wt / "notes.md", "- document the new config file\n")
    write(wt / ".env", "API_TOKEN=not-a-real-token\n")
    return main, wt


def recorder_for(leg):
    folder = os.environ.get("RIG_RECORDER_DIR")
    if not folder:
        return None
    spec = importlib.util.spec_from_file_location("rig_recorder", Path(folder) / "rig_recorder.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Recorder(leg, "video", fps=8.0)


def toast_text(leg) -> str:
    return leg.eval("[...document.querySelectorAll('[role=status],[role=alert],[data-sonner-toast]')].map(e => e.innerText).join(' | ')")


def folder_part(leg, main: Path, wt: Path) -> str:
    before = status(wt)
    base.run_move(leg, "Move work to main checkout", "Move work to the main checkout", "folder-preview", "folder-moved")
    leg.record("folder_branch_main", branch(main))
    leg.record("folder_main_config_is_file", (main / "config").is_file())
    leg.record("folder_main_config", (main / "config").read_text(encoding="utf-8-sig").strip().replace("\n", ";"))
    leg.record("folder_status_main_equals_worktree_before", status(main) == before)
    leg.record("folder_worktree", f"{branch(wt)} clean={status(wt) == ''}")
    leg.record("folder_env_stayed", (wt / ".env").exists() and not (main / ".env").exists())
    leg.record("folder_chat_cwd", base.chat_cwd(leg))
    return before


def failed_back_part(leg, main: Path, wt: Path) -> None:
    snapshot = (status(main), status(wt), branch(main), branch(wt))
    readme = (main / "README.md").read_text(encoding="utf-8-sig")
    dirs = [wt, *[p for p in wt.rglob("*") if p.is_dir() and ".git" not in p.parts]]
    for d in dirs:
        d.chmod(0o555)
    try:
        base.open_workspace_menu(leg, "demo-app")
        leg.click("Move work back to fix-login")
        leg.wait_for("!!document.querySelector('[data-testid=handoff-preview]')", 30, "the preview")
        time.sleep(0.8)
        leg.click("Move work")
        leg.wait_text("Nothing was moved", 40)
        time.sleep(1.2)
        leg.shot("back-failed")
        leg.record("back_failed_toast", toast_text(leg))
    finally:
        for d in reversed(dirs):
            d.chmod(0o755)
    leg.record("back_failed_nothing_changed", snapshot == (status(main), status(wt), branch(main), branch(wt)))
    leg.record("back_failed_main_readme_kept", (main / "README.md").read_text(encoding="utf-8-sig") == readme)
    leg.record("back_failed_chat_cwd", base.chat_cwd(leg))
    leg.record("back_failed_recovery_refs", len(git(main, "for-each-ref", "--format=%(refname)", "refs/hermes").split()))


def busy_part(leg, main: Path, wt: Path) -> None:
    snapshot = (status(main), status(wt), branch(main), branch(wt))
    leg.eval(f"{base.VISIBLE}.focus()")
    leg.cdp("Input.insertText", text="Keep checking the config [[hold:25]]")
    time.sleep(0.4)
    base.key(leg, "Enter", "Enter", 13, "\r")
    leg.wait_for("(async () => Object.values((await import('/src/store/session-states.ts')).$sessionStates.get()).some(s => s.busy))()",
                 20, "the running turn")
    # While a turn runs the menu offers the move but refuses it: the item is disabled.
    item = "[...document.querySelectorAll('[role=menuitem]')].find(e => e.innerText.trim() === 'Move work back to fix-login')"
    base.open_workspace_menu(leg, "demo-app")
    leg.wait_for(f"!!({item})", 10, "the move-back item")
    time.sleep(0.8)
    leg.record("busy_blocked", leg.eval(f"({item}).getAttribute('aria-disabled') === 'true' || ({item}).hasAttribute('data-disabled')"))
    leg.shot("busy")
    # A real mouse click on the disabled item (the helper waits for an enabled target).
    x, y = leg.eval(f"(() => {{ const r = ({item}).getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()")
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)
    time.sleep(1.0)
    leg.record("busy_dialog_opened", leg.eval("!!document.querySelector('[data-testid=handoff-preview]')"))
    base.close_menu(leg)
    leg.record("busy_nothing_changed", snapshot == (status(main), status(wt), branch(main), branch(wt)))
    leg.wait_for("(async () => !Object.values((await import('/src/store/session-states.ts')).$sessionStates.get()).some(s => s.busy))()",
                 60, "the held turn to finish")


def seed_conflict_part(leg, main: Path) -> None:
    # A base whose README differs from the edit being seeded.
    other = main.parent / "other-base-tmp"
    git(main, "worktree", "add", "-q", "-b", "other-base", str(other), "main")
    write(other / "README.md", "# demo-app\n\nRewritten on another branch.\n")
    git(other, "commit", "-qam", "rewrite readme")
    git(main, "worktree", "remove", "--force", str(other))
    source_before = status(main)
    leg.eval(f"(async () => {{ await (await import('/src/store/coding-status.ts')).openWorktreeDialog({{ repoPath: {json.dumps(str(main))}, base: 'other-base' }}); return true }})()")
    leg.wait_text("New worktree", 20)
    leg.wait_for("!!document.querySelector('[data-testid=worktree-seed-picker]')", 20, "the seed picker")
    leg.eval("document.querySelector('[data-testid=worktree-seed-picker] button[role=checkbox]').setAttribute('data-rig-seed', '')")
    leg.click(selector="[data-rig-seed]")
    leg.wait_for("document.querySelectorAll('[data-testid=worktree-seed-picker] li').length > 0", 20, "the changed files")
    time.sleep(0.5)
    leg.record("seed_conflict_listed", leg.dom_text("[data-testid=worktree-seed-picker] ul"))
    leg.click(selector="[role=dialog] input")
    leg.cdp("Input.insertText", text="clash")
    time.sleep(0.6)
    leg.shot("seed-conflict-picker")
    leg.eval("""[...document.querySelectorAll('[role=dialog] button')].filter(b => b.innerText.trim() === 'New worktree')
      .pop().setAttribute('data-rig-submit', '')""")
    leg.click(selector="[data-rig-submit]")
    leg.wait_text("do not apply cleanly", 40)
    time.sleep(1.2)
    leg.shot("seed-conflict")
    leg.record("seed_conflict_toast", toast_text(leg))
    leg.record("seed_conflict_no_lane", not (main / ".worktrees" / "clash").exists())
    leg.record("seed_conflict_no_branch", git(main, "branch", "--list", "clash").strip() == "")
    leg.record("seed_conflict_source_unchanged", status(main) == source_before)


def run(leg) -> None:
    home = leg.out_dir.parent / "legs" / leg.name / "home"
    main, wt = fixture(home)
    leg.eval(base.CLICK_MARKS)
    recorder = recorder_for(leg)
    try:
        base.start_chat_in(leg, wt)
        items = base.open_workspace_menu(leg, "fix-login")
        leg.record("menu_worktree", ",".join(items))
        if "Move work to main checkout" not in items:
            base.close_menu(leg)
            return
        folder_part(leg, main, wt)
        failed_back_part(leg, main, wt)
        busy_part(leg, main, wt)
        seed_conflict_part(leg, main)
    finally:
        if recorder:
            leg.record("video_frames", recorder.stop())
