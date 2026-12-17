"""Review one past coding turn, or the work since a chosen base, in the Review pane.

Each leg gets its own throwaway repository (main → release/1.2 → feature) as the chat's folder,
then runs five real agent turns whose file edits come from the fake model's script (turn two
commits mid-turn and leaves an uncommitted edit). The scenario then opens Review and, where the
leg has the compare menu, pins turn two after turn five, a release branch's merge base, a
refused unknown ref, a moved ref and a pruned turn. Needs ``RIG_RUN_DIR`` (the run dir ``up``
printed); ``RIG_VIDEO=1`` also records the head flow as a CDP screencast
(``shots/<leg>-flow-frames/``, assembled to MP4 by the caller).

    RIG_RUN_DIR=<run dir> just desktop-rig shoot scripts/desktop_rig/scenarios/review_past_turn.py --run <id> \\
        --expect "rvphead.turn2_files=['app.py', 'config.py']"
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

RUN = Path(os.environ.get("RIG_RUN_DIR", ""))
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
    shutil.rmtree(repo, ignore_errors=True)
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
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.3)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)
    leg.wait_for("(async () => (await import('/src/store/session.ts')).$busy.get())()", 30, f"{text!r} to start")
    leg.wait_for("(async () => !(await import('/src/store/session.ts')).$busy.get())()", 90, f"{text!r} to settle")
    time.sleep(1.5)


def review_files(leg) -> list[str]:
    return leg.eval(STORE.format(body="return r.$reviewFiles.get().map(f => f.path)"))


def settle_review(leg) -> None:
    time.sleep(0.8)
    leg.wait_for(STORE.format(body="return !r.$reviewLoading.get()"), 30, "the review list")
    time.sleep(0.6)


def click_compare(leg) -> None:
    leg.eval("document.querySelector('button[aria-label=\"Compare…\"]').click()")
    leg.wait_for("!!document.querySelector('[data-slot=\"review-compare-menu\"]')", 10, "the compare menu")
    time.sleep(0.4)


def menu_item(leg, text: str) -> None:
    """Pick the compare menu's item whose text is *text* (the turn's prompt, or the base picker)."""
    point = leg.eval(f"""(() => {{ const e = [...document.querySelectorAll(
        '[data-slot="review-compare-menu"] [role=menuitem]')].find(e => e.innerText.trim() === {json.dumps(text)});
        if (!e) throw new Error('no menu item ' + {json.dumps(text)});
        const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()""")
    leg._press(point)
    time.sleep(0.5)


class Screencast:
    """Every repainted frame of the page over its own CDP socket, with the frame's own timestamp."""

    def __init__(self, ws_url: str, out: Path):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self._ws = connect(ws_url, max_size=128 * 1024 * 1024)
        self._stop = threading.Event()
        self.frames: list[tuple[float, str]] = []
        self._ws.send(json.dumps({"id": 1, "method": "Page.startScreencast",
                                  "params": {"format": "png", "everyNthFrame": 1}}))
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        while not self._stop.is_set():
            try:
                msg = json.loads(self._ws.recv(timeout=0.5))
            except TimeoutError:
                continue
            except ConnectionClosed:
                return
            if msg.get("method") == "Page.screencastFrame":
                params = msg["params"]
                path = self.out / f"{len(self.frames):05d}.png"
                path.write_bytes(base64.b64decode(params["data"]))
                self.frames.append((params["metadata"]["timestamp"], path.name))
                self._ws.send(json.dumps({"id": 2, "method": "Page.screencastFrameAck",
                                          "params": {"sessionId": params["sessionId"]}}))

    def stop(self) -> None:
        time.sleep(1.0)
        self._stop.set()
        self._thread.join(timeout=5)
        self._ws.close()
        (self.out / "frames.json").write_text(json.dumps(self.frames), encoding="utf-8")


def page_ws(name: str) -> str:
    state = json.loads((RUN / "state.json").read_text(encoding="utf-8-sig"))
    return next(row["page_ws"] for row in state["legs"] if row["name"] == name)


def run(leg):
    if not RUN.is_dir():
        raise RuntimeError("set RIG_RUN_DIR to the run dir `up` printed")
    repo = RUN / "legs" / leg.name / "probe-repo"
    make_repo(repo)
    (RUN / "fake_model_script.json").write_text(json.dumps(script(repo)), encoding="utf-8")
    config = RUN / "legs" / leg.name / "home" / ".hermes" / "config.yaml"
    text = config.read_text(encoding="utf-8-sig")
    if "terminal:" not in text:
        config.write_text(text + f"terminal:\n  cwd: {repo}\n", encoding="utf-8")
    else:
        config.write_text(text.split("terminal:")[0] + f"terminal:\n  cwd: {repo}\n", encoding="utf-8")

    leg.goto("/")
    leg.dismiss_first_run()
    for prompt in PROMPTS:
        send(leg, prompt)
    leg.record("cwd", leg.eval("(async () => (await import('/src/store/session.ts')).$currentCwd.get())()"))
    leg.record("repo_status", git(repo, "status", "--porcelain"))
    leg.record("log", git(repo, "log", "--format=%s"))

    leg.eval(STORE.format(body="r.openReview(); return true"))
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

    cast = Screencast(page_ws(leg.name), leg.out_dir / f"{leg.name}-flow-frames") if os.environ.get("RIG_VIDEO") else None
    try:
        leg.eval(STORE.format(body="r.$reviewScope.set('uncommitted'); await r.refreshReview(); return true"))
        settle_review(leg)
        click_compare(leg)
        leg.shot("compare-menu")
        menu_item(leg, PROMPTS[1])
        settle_review(leg)
        leg.record("turn2_files", sorted(review_files(leg)))
        leg.record("turn2_banner", leg.dom_text('[data-slot="review-pin-banner"]'))
        leg.eval(STORE.format(body="const f = r.$reviewFiles.get().find(f => f.path === 'app.py'); await r.selectReviewFile(f); return true"))
        time.sleep(1.2)
        leg.shot("turn2-pinned")

        leg.click("Ask the agent to review")
        time.sleep(1.0)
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
        git(repo, "gc", "-q", "--prune=now")
        leg.eval(STORE.format(body="await r.refreshReview(); return true"))
        leg.wait_for("!!document.querySelector('[data-slot=\"review-pin-unavailable\"]')", 15, "the unavailable note")
        leg.record("pruned_files", review_files(leg))
        leg.record("pruned_note", leg.dom_text('[data-slot="review-pin-unavailable"]'))
        leg.shot("turn-pruned")
    finally:
        if cast:
            cast.stop()
