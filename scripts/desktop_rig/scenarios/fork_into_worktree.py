"""Fork an earlier reply into its own worktree, and the refusal when the folder is no repo.

Builds ``<fx>/<leg>/<token>/repo`` (a git repo, chat folder ``repo/pkg``) and a plain folder.
The chat answers twice with a commit landing between the turns, then the FIRST reply's
"Fork into new worktree" action runs. Records whether the action exists, the fork's message
count, folder and checkout commit (it must be the commit checked out at fork time, not the one
from when that reply was written), and the notice. Then the same action in a non-repo chat must
leave no new chat. ``<fx>`` is ``$RIG_FX`` (default: a per-run dir under the system scratch dir):

    RIG_FX=<dir> just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/fork_into_worktree.py \\
        --expect "head.has_fork_action=True" --expect "head.fork_messages=2" \\
        --expect "head.fork_on_own_tree=True" --expect "head.fork_at_current_commit=True" \\
        --expect "head.refused_no_chat=True"

Folder selection is setup (store setters), and the action bar's hover reveal is forced with a
style (the rig has no mouse); the fork itself is a real click. ``git worktree list`` after the fork
is recorded (``worktree_list``, paths relative to the fixture) beside the fork chat's stored folder
(``child_cwd_in_worktree_list``). ``RIG_VIDEO=<dir>`` records the page (``Leg.stop_video``).
"""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count, r.cwd ?? null]) })()"""
SELECTED = "(async () => (await import('/src/store/session.ts')).$selectedStoredSessionId.get())()"
NOTICES = """(async () => (await import('/src/store/notifications.ts')).$notifications.get()
  .map(n => [n.kind, n.title ?? '', n.message ?? '']))()"""
FORK = 'button[aria-label="Fork into new worktree"]'
REVEAL = """(() => { const s = document.createElement('style');
  s.textContent = '[data-slot="aui_msg-actions"]{opacity:1!important;pointer-events:auto!important}';
  document.head.appendChild(s); return true })()"""


def git(cwd, *args) -> str:
    return subprocess.run(["git", "-c", "user.name=rig", "-c", "user.email=rig@example.invalid", *args],
                          cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8", timeout=60).stdout.strip()


def send(leg, text: str) -> None:
    # A cold leg can still be booting its backend when the scenario starts: wait for the composer.
    leg.click(selector='[contenteditable="true"]', timeout=240)
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def new_chat_in(leg, cwd: str, text: str) -> str:
    known = {row[0] for row in leg.eval(SESSIONS)}
    leg.goto("/")
    time.sleep(1.5)
    leg.eval(f"""(async () => {{ const s = await import('/src/store/session.ts');
      s.setCurrentCwd({json.dumps(cwd)}); s.setCurrentCwdExplicit(true);
      s.setNewChatWorkspaceTarget({json.dumps(cwd)}); return true }})()""")
    send(leg, text)
    leg.wait_for(f"{SESSIONS}.then(r => r.some(([id]) => !{json.dumps(sorted(known))}.includes(id)))", 60, "chat listed")
    chat = next(row[0] for row in leg.eval(SESSIONS) if row[0] not in known)
    answered(leg, chat, 2)
    return chat


def answered(leg, chat: str, count: int) -> None:
    leg.wait_for(f"{SESSIONS}.then(r => r.some(([id, n]) => id === {json.dumps(chat)} && n >= {count}))", 90,
                 f"{count} messages")
    leg.wait_for("(async () => !(await import('/src/store/session.ts')).$busy.get())()", 60, "idle")


def click_first_fork(leg) -> None:
    leg.eval(REVEAL)
    leg.wait_for(f"document.querySelectorAll('{FORK}').length > 0", 30, "the fork action")
    leg.eval(f"(() => {{ const b = document.querySelector('{FORK}'); b.scrollIntoView({{block: 'center'}}); return true }})()")
    time.sleep(0.5)
    box = leg.eval(f"(() => {{ const r = document.querySelector('{FORK}').getBoundingClientRect(); "
                   "return [r.x + r.width / 2, r.y + r.height / 2] })()")
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=box[0], y=box[1], button="left", clickCount=1)


def run(leg) -> None:
    video = os.environ.get("RIG_VIDEO")
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg)
    finally:
        if video:
            leg.record("video_frames", str(leg.stop_video()))


def _drive(leg) -> None:
    token = f"r{int(time.time())}"
    fx = Path(os.environ.get("RIG_FX") or tempfile.mkdtemp(prefix="rig-fork-worktree-")) / leg.name / token
    repo, plain = fx / "repo", fx / "plain"
    (repo / "pkg").mkdir(parents=True)
    plain.mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    (repo / "pkg" / "app.txt").write_text("v1\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "first")
    leg.record("fixture", "<fx>/" + leg.name)
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.wait_for("(async () => (await import('/src/store/session.ts')).$gatewayState.get() === 'open')()", 90,
                 "the gateway connection")

    chat = new_chat_in(leg, str(repo / "pkg"), f"{token} first question")
    (repo / "pkg" / "app.txt").write_text("v2\n", encoding="utf-8")
    git(repo, "commit", "-qam", "second")
    current = git(repo, "rev-parse", "HEAD")
    send(leg, f"{token} second question")
    answered(leg, chat, 4)
    leg.eval(REVEAL)
    time.sleep(1)
    has_action = leg.eval(f"document.querySelectorAll('{FORK}').length > 0")
    leg.record("has_fork_action", has_action)
    leg.shot("actions")
    if not has_action:
        return

    known = {row[0] for row in leg.eval(SESSIONS)}
    click_first_fork(leg)
    leg.wait_for(f"{SELECTED}.then(id => !!id && !{json.dumps(sorted(known))}.includes(id))", 60, "the fork opens")
    fork = leg.eval(SELECTED)
    leg.wait_for("(async () => (await import('/src/store/session.ts')).$currentCwd.get().includes('.worktrees'))()",
                 30, "the fork's folder")
    cwd = leg.eval("(async () => (await import('/src/store/session.ts')).$currentCwd.get())()")
    leg.record("fork_messages", leg.eval("""(async () => { const s = await import('/src/store/session.ts');
      return s.$messages.get().filter(m => m.role === 'user' || m.role === 'assistant').length })()"""))
    leg.record("fork_on_own_tree", Path(cwd).name == "pkg" and f"{repo}/.worktrees/" in cwd)
    leg.record("fork_at_current_commit", git(cwd, "rev-parse", "HEAD") == current)
    leg.record("parent_still_on_main", git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main")
    leg.record("fork_is_new_chat", fork != chat)
    stored = next((row[2] for row in leg.eval(SESSIONS) if row[0] == fork), None)
    trees = [line.split(" ", 1)[1] for line in git(repo, "worktree", "list", "--porcelain").splitlines()
             if line.startswith("worktree ")]
    leg.record("worktree_list", [os.path.relpath(t, fx) for t in trees])
    leg.record("child_stored_cwd", stored and os.path.relpath(stored, fx))
    leg.record("child_cwd_in_worktree_list",
               bool(stored) and any(t != str(repo) and stored.startswith(t + "/") for t in trees))
    leg.hold(1)
    leg.record("notice", next((f"{t}: {m}" for k, t, m in leg.eval(NOTICES) if "worktree" in t.lower()), None))
    leg.shot("forked")

    plain_chat = new_chat_in(leg, str(plain), f"{token} plain folder")
    before = {row[0] for row in leg.eval(SESSIONS)}
    click_first_fork(leg)
    leg.wait_for(f"{NOTICES}.then(n => n.some(([k]) => k === 'error'))", 30, "the refusal")
    leg.hold(2)
    leg.record("refused_no_chat", {row[0] for row in leg.eval(SESSIONS)} == before and leg.eval(SELECTED) == plain_chat)
    leg.record("refusal", next((m for k, _t, m in leg.eval(NOTICES) if k == "error"), None))
    leg.shot("refused")
