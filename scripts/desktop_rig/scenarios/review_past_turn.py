"""Review one past coding turn, or the work since a chosen base, in the Review pane.

Each leg gets its own throwaway repository (main → release/1.2 → feature) as the chat's folder,
then runs five real agent turns whose file edits come from the fake model's script (turn two
commits mid-turn and leaves an uncommitted edit). The scenario then opens Review and, where the
leg has the compare menu, pins turn two after turn five, a release branch's merge base, a
refused unknown ref, a moved ref and a private turn snapshot. Needs ``RIG_RUN_DIR`` (the run dir ``up``
printed). Each leg writes its continuous recording in shots/<leg>-flow-frames/.

    RIG_RUN_DIR=<run dir> just desktop-rig shoot scripts/desktop_rig/scenarios/review_past_turn.py --run <id> \
        --expect "rvphead.shortcut_files=['app.py', 'config.py']"
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


RUN = Path(os.environ["RIG_RUN_DIR"]).resolve()
PROMPTS = [
    "Turn 1: add the greeting module",
    "Turn 2: commit the config and tune the app",
    "Turn 3: add a command line entry point",
    "Turn 4: add a test for the greeting",
    "Turn 5: write the README",
]
GIT_ID = ["-c", "user.name=Rig", "-c", "user.email=rig@example.invalid"]

STORE = "(async () => {{ const r = await import('/src/store/review.ts'); const g = await import('/src/store/review-range.ts').catch(() => null); {body} }})()"


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *GIT_ID, *args], cwd=repo, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=60).stdout.strip()


def make_repo(repo: Path) -> None:
    repo.mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    (repo / "app.py").write_text("print('v0')\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "Initial app")
    git(repo, "checkout", "-qb", "release/1.2")
    (repo / "release.txt").write_text("1.2 release notes\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "Prepare 1.2")
    git(repo, "checkout", "-qb", "feature")


def script(repo: Path) -> list[dict]:
    def write(name: str, text: str) -> list[dict]:
        return [{"name": "write_file", "arguments": {"path": str(repo / name), "content": text}}]

    commit = [{"name": "terminal", "arguments": {
        "command": f"git -C {repo} {' '.join(GIT_ID)} add config.py && git -C {repo} {' '.join(GIT_ID)} commit -qm 'Add config'"}}]
    return [
        {"when": PROMPTS[0], "steps": [write("greet.py", "def greet(name):\n    return f'hi {name}'\n")]},
        {"when": PROMPTS[1], "steps": [write("config.py", "DEBUG = False\n"), commit,
                                       [{"name": "read_file", "arguments": {"path": str(repo / "app.py")}}],
                                       write("app.py", "from greet import greet\nprint(greet('world'))\n")]},
        {"when": PROMPTS[2], "steps": [write("cli.py", "import sys\nfrom greet import greet\nprint(greet(sys.argv[1]))\n")]},
        {"when": PROMPTS[3], "steps": [write("test_greet.py", "from greet import greet\n\ndef test_greet():\n    assert greet('a') == 'hi a'\n")]},
        {"when": PROMPTS[4], "steps": [write("README.md", "# Greeter\n")]},
    ]


def busy(leg) -> bool:
    return bool(leg.eval("(async () => (await import('/src/store/session.ts')).$busy.get())()"))


def send(leg, text: str) -> None:
    leg.wait_for("""(() => { const e = [...document.querySelectorAll('[contenteditable="true"]')]
        .find(e => e.getBoundingClientRect().width > 200); if (!e) return false; e.focus(); return true })()""",
                 30, "the composer")
    count = leg.eval("(async () => (await import('/src/store/session.ts')).$messages.get().length)()")
    leg.cdp("Input.insertText", text=text)
    leg.hold(0.3)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)
    leg.wait_for(f"(async () => (await import('/src/store/session.ts')).$messages.get().length > {count})()", 30, f"{text!r} to start")
    leg.wait_for("(async () => { const s = await import('/src/store/session.ts'); return !s.$busy.get() && s.$messages.get().at(-1)?.role === 'assistant' })()", 90, f"{text!r} to settle")
    leg.hold(1.5)


def review_files(leg) -> list[str]:
    return leg.eval(STORE.format(body="return r.$reviewFiles.get().map(f => f.path)"))


def settle_review(leg) -> None:
    leg.hold(0.8)
    leg.wait_for(STORE.format(body="return !r.$reviewLoading.get()"), 30, "the review list")
    leg.hold(0.6)


def click_compare(leg) -> None:
    leg.click(selector='button[aria-label="Compare…"]')
    leg.wait_for("!!document.querySelector('[data-slot=\"review-compare-menu\"]')", 10, "the compare menu")
    leg.hold(0.4)


def menu_item(leg, text: str) -> None:
    """Pick the compare menu's item whose text is *text* (the turn's prompt, or the base picker)."""
    point = leg.eval(f"""(() => {{ const e = [...document.querySelectorAll(
        '[data-slot="review-compare-menu"] [role=menuitem]')].find(e => e.innerText.trim() === {json.dumps(text)});
        if (!e) throw new Error('no menu item ' + {json.dumps(text)});
        const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()""")
    leg._press(point)
    leg.hold(0.5)


def run(leg):
    if RUN != leg.out_dir.parent.resolve() or not RUN.is_dir():
        raise RuntimeError("set RIG_RUN_DIR to the run dir `up` printed")
    repo = RUN / "legs" / leg.name / "probe-repo"
    make_repo(repo)
    (RUN / "fake_model_script.json").write_text(json.dumps(script(repo)), encoding="utf-8")
    leg.assert_redesign_shell(timeout=120)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.eval(f"""(async () => {{ const s = await import('/src/store/session.ts');
        const cwd = {json.dumps(str(repo))}; s.setCurrentCwd(cwd); s.setCurrentCwdExplicit(true);
        s.setNewChatWorkspaceTarget(cwd); return true }})()""")
    leg.start_video(leg.out_dir / f"{leg.name}-flow-frames")
    try:
        drive(leg, repo)
        leg.hold(1.2)
    finally:
        leg.stop_video()


def drive(leg, repo):
    for prompt in PROMPTS:
        send(leg, prompt)
    leg.record("cwd", leg.eval("(async () => (await import('/src/store/session.ts')).$currentCwd.get())()"))
    leg.record("repo_status", git(repo, "status", "--porcelain"))
    leg.record("log", git(repo, "log", "--format=%s"))

    links = leg.eval("document.querySelectorAll('[data-slot=review-past-turn]').length")
    leg.record("past_links", links)
    leg.shot("earlier-replies")
    if links >= 4:
        leg.eval("document.querySelector('[data-slot=review-past-turn]').scrollIntoView({block:'center'})")
        leg.hold(0.8)
        leg.eval("document.querySelector('[data-slot=review-past-turn]').click()")
        settle_review(leg)
        leg.record("first_files", sorted(review_files(leg)))
        leg.shot("first-turn")
        leg.hold(1)
    if links >= 3:
        leg.eval("document.querySelectorAll('[data-slot=review-past-turn]')[document.querySelectorAll('[data-slot=review-past-turn]').length-3].scrollIntoView({block:'center'})")
        leg.hold(1)
        leg.eval("document.querySelectorAll('[data-slot=review-past-turn]')[document.querySelectorAll('[data-slot=review-past-turn]').length-3].click()")
        settle_review(leg)
        leg.record("shortcut_files", sorted(review_files(leg)))
        leg.shot("shortcut")
    else:
        leg.eval(STORE.format(body="r.revealReview(); return true"))
    settle_review(leg)
    has_compare = bool(leg.eval("!!document.querySelector('button[aria-label=\"Compare…\"]')"))
    leg.record("has_compare", has_compare)

    leg.eval(STORE.format(body="r.$reviewScope.set('lastTurn'); await r.refreshReview(); return true"))
    settle_review(leg)
    leg.record("last_turn_files", review_files(leg))
    leg.shot("last-turn-scope")
    leg.eval(STORE.format(body="r.$reviewScope.set('branch'); await r.refreshReview(); return true"))
    settle_review(leg)
    leg.record("branch_files", review_files(leg))
    leg.shot("branch-scope")

    if not has_compare:
        return

    compare(leg, repo)


def compare(leg, repo):
    leg.eval(STORE.format(body="r.$reviewScope.set('uncommitted'); await r.refreshReview(); return true"))
    settle_review(leg)
    click_compare(leg)
    leg.shot("compare-menu")
    menu_item(leg, PROMPTS[1])
    settle_review(leg)
    leg.record("turn2_files", sorted(review_files(leg)))
    leg.record("turn2_banner", leg.dom_text('[data-slot="review-pin-banner"]'))
    leg.eval(STORE.format(body="const f = r.$reviewFiles.get().find(f => f.path === 'app.py'); await r.selectReviewFile(f); return true"))
    leg.hold(1.2)
    leg.shot("turn2-pinned")

    leg.click("Ask the agent to review")
    leg.hold(1.0)
    leg.record("composer", leg.eval("""(() => { const e = [...document.querySelectorAll('[contenteditable="true"]')]
        .find(e => e.getBoundingClientRect().width > 200); return e ? e.innerText.trim() : null })()"""))
    leg.shot("ask-review-prefilled")

    click_compare(leg)
    menu_item(leg, "Branch, tag or commit…")
    leg.wait_for("!!document.querySelector('[data-slot=\"review-base-form\"] input')", 10, "the base form")
    leg.eval("document.querySelector('[data-slot=\"review-base-form\"] input').focus()")
    leg.cdp("Input.insertText", text="no-such-branch")
    leg.click("Compare")
    leg.wait_for("!!document.querySelector('[data-slot=\"review-base-form\"] [role=alert]')", 10, "the refusal")
    leg.record("refusal", leg.dom_text('[data-slot="review-base-form"] [role=alert]'))
    leg.record("scope_after_refusal", leg.eval(STORE.format(body="return [r.$reviewScope.get(), g && g.$reviewPin.get() && g.$reviewPin.get().kind]")))
    leg.shot("base-refused")

    leg.eval("""(() => { const i = document.querySelector('[data-slot="review-base-form"] input');
        i.focus(); i.select(); return true })()""")
    leg.cdp("Input.insertText", text="release/1.2")
    leg.click("Compare")
    leg.wait_for("document.querySelector('[data-slot=\"review-pin-banner\"]')?.dataset.pinKind === 'target'", 15, "the base pin")
    settle_review(leg)
    leg.record("base_files", sorted(review_files(leg)))
    leg.record("base_banner", leg.dom_text('[data-slot="review-pin-banner"]'))
    leg.record("fork_point", git(repo, "merge-base", "HEAD", "release/1.2"))
    leg.shot("base-pinned")

    tree = git(repo, "rev-parse", "release/1.2^{tree}")
    moved = git(repo, "commit-tree", tree, "-p", "release/1.2", "-m", "Release hotfix")
    git(repo, "update-ref", "refs/heads/release/1.2", moved)
    leg.eval(STORE.format(body="await r.refreshReview(); return true"))
    leg.wait_for("!!document.querySelector('[data-slot=\"review-pin-drift\"]')", 15, "the moved-ref note")
    leg.record("drift", leg.dom_text('[data-slot="review-pin-drift"]'))
    leg.record("base_after_move", leg.eval(STORE.format(body="return g.$reviewPin.get().base")))
    leg.shot("base-moved")

    click_compare(leg)
    menu_item(leg, PROMPTS[2])
    settle_review(leg)
    # Turn three added a new, uncommitted file. Its tree must be readable in Review but
    # absent from the checkout, not merely unreachable from the current branch.
    tip = leg.eval(STORE.format(body="return g.$reviewPin.get().head"))
    object_type = git(repo, "cat-file", "--batch-check", "--batch-all-objects")
    if not tip or any(line.startswith(tip + " ") for line in object_type.splitlines()):
        raise AssertionError("turn tree missing or present in the checkout")
    leg.record("private_files", sorted(review_files(leg)))
    leg.shot("turn-private")
