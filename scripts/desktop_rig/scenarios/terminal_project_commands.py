"""Project commands in the terminal menu (DEV-021): review, run in two worktrees, re-review on change.

Builds a throwaway git repo with one extra worktree under the run dir. Its checked-in
``.hermes/commands.json`` has a test command that passes in the main checkout and fails in the
worktree (which holds ``broken.txt``). The scenario picks the main checkout as the session folder,
opens the terminal rail's menu, runs the test (reviewing the file first), runs the same test in
the worktree, then edits the file and checks the next run asks for a review again. A leg without
the menu (main) shoots the terminal rail and stops::

    just desktop-rig shoot scripts/desktop_rig/scenarios/terminal_project_commands.py \\
        --expect "head.main_code=0" --expect "head.worktree_code=1" --expect "head.changed_asks_review=True" \\
        --expect "head.changed_cancel_ran=False"
"""

import json
import os
import subprocess
import time
from pathlib import Path

TEST_SH = """echo "Running 3 checks in $(basename "$PWD") (CI=$CI)"
sleep 1
if [ -f broken.txt ]; then echo "FAIL: broken.txt is present"; exit 1; fi
echo "3 passed"
"""

COMMANDS = {"commands": [
    {"id": "test", "label": "Unit tests", "command": "sh scripts/test.sh", "env": {"CI": "1"}},
    {"id": "docs", "label": "Build docs", "command": "echo building docs && echo done", "cwd": "docs"},
]}

RUN_TABS = """(async () => { const m = await import('/src/app/right-sidebar/terminal/terminals.ts');
  return m.$terminals.get().filter(t => t.run).length })()"""
MENU = "[...document.querySelectorAll('[role=menu]')].map(e => e.innerText).join('\\n')"


def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "Rig", "GIT_AUTHOR_EMAIL": "rig@example.invalid",
           "GIT_COMMITTER_NAME": "Rig", "GIT_COMMITTER_EMAIL": "rig@example.invalid"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True, encoding="utf-8", timeout=60).stdout


def make_fixture(base: Path) -> tuple[Path, Path]:
    repo = base / "shop-app"
    (repo / ".hermes").mkdir(parents=True)
    (repo / "scripts").mkdir()
    (repo / "docs").mkdir()
    (repo / ".hermes" / "commands.json").write_text(json.dumps(COMMANDS, indent=2), encoding="utf-8")
    (repo / "scripts" / "test.sh").write_text(TEST_SH, encoding="utf-8")
    (repo / "docs" / "README.md").write_text("# Shop app\n", encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "init")
    lane = repo / ".worktrees" / "fix-login"
    _git(repo, "worktree", "add", "-q", "-b", "fix-login", str(lane))
    (lane / "broken.txt").write_text("not fixed yet\n", encoding="utf-8")
    return repo.resolve(), lane.resolve()


def set_cwd(leg, path: Path) -> None:
    leg.eval(f"""(async () => {{ const s = await import('/src/store/session.ts');
      s.setCurrentCwd({json.dumps(str(path))}); return true }})()""")
    time.sleep(1.0)


def open_terminal(leg) -> None:
    leg.eval("""(async () => { const s = await import('/src/app/right-sidebar/store.ts');
      s.setTerminalTakeover(true); return true })()""")
    time.sleep(1.5)


def open_menu(leg) -> None:
    leg.click(selector='[data-slot="terminal-new-on"]')
    leg.wait_for("!!document.querySelector('[role=menu]')", 15, "the terminal menu")
    time.sleep(0.6)


def close_menu(leg) -> None:
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    time.sleep(0.5)


def wait_result(leg, root: Path, timeout: float = 30):
    key = json.dumps(f"{root}\ntest")
    expr = f"""(async () => {{ const m = await import('/src/app/right-sidebar/terminal/project-commands.ts');
      const r = m.$projectCommandResults.get()[{key}]; return r ? [r.code] : null }})()"""
    return leg.wait_for(expr, timeout, f"a result for {root}")[0]


def quiet_shell_prompt(home: Path) -> None:
    """A neutral prompt in the leg's own home, so shots never show this host's user and name."""
    for rc in (".profile", ".bashrc"):
        path = home / rc
        if not path.exists():
            path.write_text("PS1='\\W \\$ '\n", encoding="utf-8")
    (home / ".sudo_as_admin_successful").touch()


def run(leg) -> None:
    quiet_shell_prompt(leg.out_dir.parent / "legs" / leg.name / "home")
    main_root, lane = make_fixture(leg.out_dir.parent / f"fixture-{leg.name}-{int(time.time())}")
    leg.goto("/")
    leg.dismiss_first_run()
    set_cwd(leg, main_root)
    open_terminal(leg)
    has_menu = bool(leg.eval("!!document.querySelector('[data-slot=\"terminal-new-on\"]')"))
    leg.record("menu_trigger", has_menu)
    leg.shot("1-terminal-rail")
    if not has_menu:
        return

    open_menu(leg)
    leg.wait_for("!!document.querySelector('[data-project-command=\"test\"]')", 20, "the project commands")
    leg.record("menu_unreviewed", leg.eval(MENU))
    leg.shot("2-menu-unreviewed")

    leg.click(selector='[data-project-command="test"]')
    leg.wait_text("Review project commands", 15)
    leg.record("review_text", leg.eval("document.querySelector('[role=dialog]')?.innerText || ''"))
    leg.shot("3-review")
    leg.click("Trust these commands")
    leg.record("main_code", wait_result(leg, main_root))
    time.sleep(1.0)
    leg.shot("4-main-passed")

    set_cwd(leg, lane)
    open_menu(leg)
    leg.wait_for("!!document.querySelector('[data-project-command=\"test\"]')", 20, "the worktree's commands")
    leg.record("worktree_before", leg.dom_text('[data-project-command="test"] [data-project-command-status]'))
    leg.shot("5-menu-worktree-never-run")
    leg.click(selector='[data-project-command="test"]')
    leg.record("worktree_code", wait_result(leg, lane))
    leg.record("worktree_asked_review", bool(leg.eval("!!document.querySelector('[role=dialog]')")))
    time.sleep(1.0)
    leg.shot("6-worktree-failed")

    open_menu(leg)
    leg.record("worktree_status", leg.eval(
        "document.querySelector('[data-project-command=\"test\"] [data-project-command-status]')?.dataset.projectCommandStatus"))
    leg.shot("7-menu-worktree-failed")
    close_menu(leg)
    set_cwd(leg, main_root)
    open_menu(leg)
    leg.wait_for("!!document.querySelector('[data-project-command=\"test\"]')", 20, "the main commands")
    leg.record("main_status", leg.eval(
        "document.querySelector('[data-project-command=\"test\"] [data-project-command-status]')?.dataset.projectCommandStatus"))
    close_menu(leg)

    changed = {"commands": [{**COMMANDS["commands"][0], "command": "sh scripts/test.sh && sh scripts/deploy.sh"},
                            COMMANDS["commands"][1]]}
    (main_root / ".hermes" / "commands.json").write_text(json.dumps(changed, indent=2), encoding="utf-8")
    tabs_before = leg.eval(RUN_TABS)
    open_menu(leg)
    leg.wait_text("Commands changed", 20)
    leg.shot("8-menu-changed")
    leg.click(selector='[data-project-command="test"]')
    leg.wait_text("changed since you last trusted it", 15)
    leg.record("changed_asks_review", "scripts/deploy.sh" in (leg.eval("document.querySelector('[role=dialog]')?.innerText") or ""))
    leg.shot("9-review-changed")
    leg.click("Cancel")
    time.sleep(1.5)
    leg.record("changed_cancel_ran", leg.eval(RUN_TABS) != tabs_before)
