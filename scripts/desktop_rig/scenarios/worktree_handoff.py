"""Hand a chat's work between a worktree and the main checkout, and seed a new worktree (DEV-017/018).

Builds a synthetic repo in the leg's fake home (``~/code/demo-app``, branch ``main``) with a
linked worktree ``.worktrees/fix-login`` on ``fix-login`` (one commit ahead; staged, unstaged,
new and ignored files), starts a chat there, then:

1. opens the workspace menu (``menu-worktree``); a leg without "Move work to main checkout"
   (main) stops the hand-off part here;
2. previews and runs the move (``preview``, ``moved``), reading both checkouts' git state and
   the chat's folder back;
3. moves it back (``back-preview``, ``moved-back``);
4. dirties the main checkout on an overlapping file and shows the refusal (``blocked``), proving
   neither checkout changed;
5. opens New worktree from the dirty main checkout, ticks "Bring uncommitted changes" plus one
   new file (``seed-picker``; absent on main), starts the lane and reads its files back.

``RIG_RECORD_LEGS=<leg,...>`` records those legs' whole run as an MP4 through a second CDP
session's screencast (every real paint, real timing) into ``<run>/video/<leg>.mp4``::

    RIG_RECORD_LEGS=dev17head just desktop-rig shoot scripts/desktop_rig/scenarios/worktree_handoff.py \\
        --expect "dev17head.moved_branch_main=fix-login" --expect "dev17head.blocked=True"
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

ID = ["-c", "user.email=demo@example.com", "-c", "user.name=Demo"]
EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *ID, *args], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60).stdout


def status(cwd: Path) -> str:
    lines = git(cwd, "status", "--porcelain=v1", "--untracked-files=all").splitlines()
    return "|".join(line for line in lines if ".worktrees/" not in line)


def branch(cwd: Path) -> str:
    return git(cwd, "branch", "--show-current").strip() or "(detached)"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def fixture(home: Path) -> tuple[Path, Path]:
    main = home / "code" / "demo-app"
    shutil.rmtree(main, ignore_errors=True)
    main.mkdir(parents=True)
    git(main, "init", "-q", "-b", "main")
    write(main / ".gitignore", ".env\nnode_modules/\n")
    write(main / "README.md", "# demo-app\n\nA tiny sign-in demo.\n")
    write(main / "src" / "login.js", "export function login(user) {\n  return user.name\n}\n")
    git(main, "add", ".")
    git(main, "commit", "-qm", "init")
    wt = main / ".worktrees" / "fix-login"
    git(main, "worktree", "add", "-q", "-b", "fix-login", str(wt))
    write(wt / "src" / "session.js", "export const TTL = 3600\n")
    git(wt, "add", ".")
    git(wt, "commit", "-qm", "add session ttl")
    write(wt / "src" / "login.js", "export function login(user) {\n  if (!user) throw new Error('no user')\n  return user.name\n}\n")
    git(wt, "add", "src/login.js")
    write(wt / "README.md", "# demo-app\n\nA tiny sign-in demo.\n\nLogin now rejects an empty user.\n")
    write(wt / "notes" / "todo.md", "- add a test for the empty user\n")
    write(wt / ".env", "API_TOKEN=not-a-real-token\n")
    return main, wt


class Recorder:
    """Screencast of a leg's page through its own CDP session, saved as an MP4 at real timing."""

    def __init__(self, leg, out: Path):
        self.out, self.frames, self.stop = out, [], threading.Event()
        peer = leg._ws.socket.getpeername()
        self.ws = connect(f"ws://127.0.0.1:{peer[1]}{leg._ws.request.path}", max_size=64 * 1024 * 1024)
        self.dir = out.with_suffix("")
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir(parents=True)
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.ws.send(json.dumps({"id": 1, "method": "Page.startScreencast",
                                 "params": {"format": "jpeg", "quality": 90, "everyNthFrame": 1}}))
        self.thread.start()

    def _loop(self) -> None:
        while not self.stop.is_set():
            try:
                msg = json.loads(self.ws.recv(timeout=0.5))
            except TimeoutError:
                continue
            except (OSError, ConnectionClosed):  # the take ended and the socket closed
                return
            if msg.get("method") != "Page.screencastFrame":
                continue
            params = msg["params"]
            path = self.dir / f"{len(self.frames):06d}.jpg"
            path.write_bytes(base64.b64decode(params["data"]))
            self.frames.append((path, params["metadata"]["timestamp"]))
            self.ws.send(json.dumps({"id": 2, "method": "Page.screencastFrameAck",
                                     "params": {"sessionId": params["sessionId"]}}))

    def finish(self) -> str:
        time.sleep(1.5)
        self.stop.set()
        self.thread.join(5)
        self.ws.close()
        lines = []
        for (path, stamp), nxt in zip(self.frames, [*self.frames[1:], (None, self.frames[-1][1] + 1.5)]):
            lines += [f"file '{path}'", f"duration {max(nxt[1] - stamp, 0.001):.3f}"]
        lines.append(f"file '{self.frames[-1][0]}'")
        listing = self.dir / "frames.txt"
        listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "18", "-movflags", "+faststart",
                        str(self.out)], check=True, timeout=300)
        return str(self.out)


CLICK_MARKS = """(() => { if (window.__rigMarks) return; window.__rigMarks = true;
  document.addEventListener('mousedown', e => { const d = document.createElement('div');
    d.style.cssText = `position:fixed;left:${e.clientX - 14}px;top:${e.clientY - 14}px;width:28px;height:28px;
      border-radius:50%;border:3px solid #f59e0b;pointer-events:none;z-index:2147483647;transition:all .5s`;
    document.body.appendChild(d); requestAnimationFrame(() => { d.style.opacity = '0'; d.style.transform = 'scale(1.8)' });
    setTimeout(() => d.remove(), 600) }, true) })()"""


def key(leg, name: str, code: str, vk: int, text: str | None = None) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=name, code=code, windowsVirtualKeyCode=vk,
                **({"text": text} if text and kind == "keyDown" else {}))
    time.sleep(0.3)


def start_chat_in(leg, folder: Path) -> None:
    # A dialog an earlier attempt left open would take this run's Enter.
    for _ in range(3):
        key(leg, "Escape", "Escape", 27)
    leg.wait_for("!document.querySelector('[role=dialog]')", 10, "no open dialog")
    # Toasts an earlier attempt raised are not part of this take.
    leg.eval("(async () => { (await import('/src/store/notifications.ts')).$notifications.set([]); return true })()")
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
    leg.eval(f"""(async () => {{ const s = await import('/src/store/session.ts'); s.setCurrentCwd({json.dumps(str(folder))});
      s.setCurrentCwdExplicit(true); s.setNewChatWorkspaceTarget({json.dumps(str(folder))}); return true }})()""")
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text="Tidy up the login fix")
    time.sleep(0.5)
    key(leg, "Enter", "Enter", 13, "\r")
    leg.wait_for("[...document.querySelectorAll('[data-message-id]')].some(e => /done/.test(e.innerText))", 60,
                 "the reply")
    time.sleep(1.0)


def chat_cwd(leg) -> str:
    return leg.eval("(async () => (await import('/src/store/session.ts')).$currentCwd.get())()")


def open_workspace_menu(leg, label: str) -> list[str]:
    # The redesign's bottom bar: the folder chip carries the checkout's name.
    finder = f"""[...document.querySelectorAll('button')].find(e => {{ const r = e.getBoundingClientRect();
      return r.width > 0 && r.top > window.innerHeight - 80 && e.innerText.trim() === {json.dumps(label)} }})"""
    leg.wait_for(f"!!({finder})", 30, f"the workspace chip {label!r}")
    leg.eval(f"({finder}).setAttribute('data-rig-workspace', '')")
    leg.click(selector="[data-rig-workspace]")
    leg.wait_for("document.querySelectorAll('[role=menuitem]').length > 0", 10, "the workspace menu")
    time.sleep(0.8)  # the menu re-reads git when it opens
    return leg.eval("[...document.querySelectorAll('[role=menuitem]')].map(e => e.innerText.trim())")


def close_menu(leg) -> None:
    key(leg, "Escape", "Escape", 27)


def run_move(leg, item: str, title: str, shot_preview: str, shot_done: str) -> None:
    leg.click(item)
    leg.wait_text(title, 20)
    leg.wait_for("!!document.querySelector('[data-testid=handoff-preview]')", 30, "the preview")
    time.sleep(0.8)
    leg.shot(shot_preview)
    leg.click("Move work")
    leg.wait_text("Work moved", 30)
    time.sleep(1.2)
    leg.shot(shot_done)


def handoff_part(leg, main: Path, wt: Path) -> None:
    before = status(wt)
    run_move(leg, "Move work to main checkout", "Move work to the main checkout", "preview", "moved")
    leg.record("moved_branch_main", branch(main))
    leg.record("moved_status_main_equals_worktree_before", status(main) == before)
    leg.record("moved_worktree", f"{branch(wt)} clean={status(wt) == ''}")
    leg.record("moved_env_stayed", (wt / ".env").exists() and not (main / ".env").exists())
    leg.record("moved_chat_cwd", chat_cwd(leg))
    leg.record("recovery_refs", git(main, "for-each-ref", "--format=%(refname)", "refs/hermes").strip())

    items = open_workspace_menu(leg, "demo-app")
    leg.record("menu_main", ",".join(items))
    leg.shot("menu-main")
    run_move(leg, "Move work back to fix-login", "Move work back to fix-login", "back-preview", "moved-back")
    leg.record("back_branch_worktree", branch(wt))
    leg.record("back_status_restored", status(wt) == before)
    leg.record("back_main", f"{branch(main)} clean={status(main) == ''}")
    leg.record("back_chat_cwd", chat_cwd(leg))

    write(main / "README.md", "# demo-app\n\nMy own README edit.\n")
    snapshot = (status(main), status(wt), branch(main), branch(wt))
    open_workspace_menu(leg, "fix-login")
    leg.click("Move work to main checkout")
    leg.wait_for("!!document.querySelector('[data-testid=handoff-blockers]')", 30, "the refusal")
    time.sleep(0.8)
    leg.record("blocked_text", leg.dom_text("[data-testid=handoff-blockers]"))
    leg.record("blocked", leg.eval("""[...document.querySelectorAll('[role=dialog] button')]
      .find(b => b.innerText.trim() === 'Move work').disabled"""))
    leg.shot("blocked")
    leg.click("Cancel")
    leg.record("blocked_nothing_changed", snapshot == (status(main), status(wt), branch(main), branch(wt)))
    leg.record("blocked_chat_cwd", chat_cwd(leg))


def seed_part(leg, main: Path) -> None:
    write(main / "scratch.txt", "try the retry idea\n")
    write(main / ".env", "API_TOKEN=not-a-real-token\n")
    source_before = status(main)
    leg.eval(f"(async () => {{ await (await import('/src/store/coding-status.ts')).openWorktreeDialog({{ repoPath: {json.dumps(str(main))} }}); return true }})()")
    leg.wait_text("New worktree", 20)
    time.sleep(0.8)
    picker = leg.eval("!!document.querySelector('[data-testid=worktree-seed-picker]')")
    leg.record("seed_picker", picker)
    if not picker:
        leg.shot("new-worktree")
        close_menu(leg)
        return
    leg.eval("document.querySelector('[data-testid=worktree-seed-picker] button[role=checkbox]').setAttribute('data-rig-seed', '')")
    leg.click(selector="[data-rig-seed]")
    leg.wait_for("document.querySelectorAll('[data-testid=worktree-seed-picker] li').length > 0", 20, "the changed files")
    leg.eval("""[...document.querySelectorAll('[data-testid=worktree-seed-picker] li')]
      .find(li => li.innerText.includes('scratch.txt')).querySelector('button').setAttribute('data-rig-new-file', '')""")
    leg.click(selector="[data-rig-new-file]")
    time.sleep(0.5)
    leg.record("seed_listed", leg.dom_text("[data-testid=worktree-seed-picker] ul"))
    leg.click(selector='[role=dialog] input')
    leg.cdp("Input.insertText", text="try-retry")
    time.sleep(0.8)
    leg.shot("seed-picker")
    # The dialog's submit button repeats its title ("New worktree").
    leg.eval("""[...document.querySelectorAll('[role=dialog] button')].filter(b => b.innerText.trim() === 'New worktree')
      .pop().setAttribute('data-rig-submit', '')""")
    leg.click(selector="[data-rig-submit]")
    lane = main / ".worktrees" / "try-retry"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not (lane / "scratch.txt").exists():
        time.sleep(0.5)
    time.sleep(2.0)
    leg.record("seed_lane_files", json.dumps({name: (lane / name).exists() for name in ("README.md", "scratch.txt", ".env")}))
    leg.record("seed_lane_readme", (lane / "README.md").read_text(encoding="utf-8-sig") if lane.exists() else "")
    leg.record("seed_lane_status", status(lane) if lane.exists() else "")
    leg.record("seed_source_unchanged", status(main) == source_before)
    leg.shot("seeded")


def run(leg) -> None:
    home = leg.out_dir.parent / "legs" / leg.name / "home"
    main, wt = fixture(home)
    recorder = None
    if leg.name in os.environ.get("RIG_RECORD_LEGS", "").split(","):
        leg.eval(CLICK_MARKS)
        recorder = Recorder(leg, leg.out_dir.parent / "video" / f"{leg.name}.mp4")
        recorder.start()
    try:
        start_chat_in(leg, wt)
        leg.record("start_chat_cwd", chat_cwd(leg))
        items = open_workspace_menu(leg, "fix-login")
        leg.record("menu_worktree", ",".join(items))
        leg.shot("menu-worktree")
        if "Move work to main checkout" in items:
            handoff_part(leg, main, wt)
        else:
            close_menu(leg)
        seed_part(leg, main)
    finally:
        if recorder:
            leg.record("video", recorder.finish())
