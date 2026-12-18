"""Review > Last turn across a project's attached folders (client + server, both editing src/index.ts).

Per leg: two disposable git repos ``client`` and ``server`` under the run dir, each with a committed
``src/index.ts``; a project ``App <token>`` with both folders attached; a chat started in ``client``
whose turn is answered by the rig's fake model. The fake model makes no tool calls, so right after the
turn the scenario writes the edits to both ``src/index.ts`` files (standing in for the agent's edit
tools) and opens Review on Last turn. Then ``server`` is renamed away (an unmounted folder) and
Review refreshed, then restored and picked as the folder to review.

    RIG_TURN_ROOTS_VIDEO=<dir> just desktop-rig shoot --run "$RUN" \\
        scripts/desktop_rig/scenarios/review_turn_roots.py \\
        --expect "head.roots=client:ok:+2-1,server:ok:+3-1" --expect "head.disconnected=client:ok:+2-1,server:unavailable:+0-0"

Folder selection and the edits are setup (store setters / file writes), not the feature under test.
"""

import json
import os
import subprocess
import time
from pathlib import Path

ORIGINAL = "export function main(): string {\n  return 'v1'\n}\n"
EDITS = {
    "client": "export function main(): string {\n  return 'client v2'\n}\n\nexport const retries = 3\n",
    "server": "export function main(): string {\n  return 'server v2'\n}\n\nexport const port = 8080\nexport const host = 'localhost'\n",
}

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

ROOTS = """(async () => { const m = await import('/src/store/review-turn-roots.ts').catch(() => null);
  if (!m) return 'unsupported';
  return m.$reviewTurnRoots.get().map(r => `${r.label}:${r.status}:+${r.added}-${r.removed}`).join(',') })()"""

PANE = """(async () => { const r = await import('/src/store/review.ts');
  return JSON.stringify({ repo: (r.reviewRepoCwd() || '').split('/').pop(),
    files: r.$reviewFiles.get().map(f => f.path) }) })()"""


def git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=rig", "-c", "user.email=rig@example.invalid", *args],
                   cwd=cwd, check=True, capture_output=True, timeout=30)


def make_repo(path: Path) -> None:
    (path / "src").mkdir(parents=True, exist_ok=True)
    (path / "src" / "index.ts").write_text(ORIGINAL, encoding="utf-8")
    git(path, "init", "-q", "-b", "main")
    git(path, "add", ".")
    git(path, "commit", "-q", "-m", "init")


def send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]', timeout=90)
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def chat_in(leg, cwd: Path, text: str) -> str:
    known = {sid for sid, _ in leg.eval(SESSIONS)}
    leg.goto("/")
    leg.hold(1.5)
    leg.eval(f"""(async () => {{ const s = await import('/src/store/session.ts');
      s.setCurrentCwd({json.dumps(str(cwd))}); s.setCurrentCwdExplicit(true);
      s.setNewChatWorkspaceTarget({json.dumps(str(cwd))}); return true }})()""")
    send(leg, text)
    leg.wait_for(f"{SESSIONS}.then(r => r.some(([id]) => !{json.dumps(sorted(known))}.includes(id)))", 60, "chat listed")
    chat = next(sid for sid, _ in leg.eval(SESSIONS) if sid not in known)
    leg.wait_for(f"{SESSIONS}.then(r => r.some(([id, n]) => id === {json.dumps(chat)} && n >= 2))", 60, "answered")
    return chat


def refresh_review(leg) -> None:
    leg.click(selector='button[aria-label="Refresh tree"]')
    leg.hold(2.0)


def run(leg) -> None:
    token = f"r{int(time.time())}"
    fx = leg.out_dir.parent / "turn-roots" / leg.name / token
    client, server = fx / "client", fx / "server"
    make_repo(client)
    make_repo(server)
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.dismiss_first_run()
    leg.wait_for("(async () => (await import('/src/store/session.ts')).$gatewayState.get() === 'open')()", 90,
                 "the gateway connection")
    project = leg.eval(f"""(async () => {{ const p = await import('/src/store/projects.ts');
      const made = await p.createProject({{ name: 'App {token}', folders: [{json.dumps(str(client))}, {json.dumps(str(server))}],
        primaryPath: {json.dumps(str(client))} }});
      await p.refreshProjectTree(); return made && made.id }})()""")
    leg.wait_for(f"(async () => (await import('/src/store/projects.ts')).$projectTree.get()"
                 f".some(n => n.id === {json.dumps(project)} && (n.folders || []).length === 2))()", 60, "project in tree")

    video = os.environ.get("RIG_TURN_ROOTS_VIDEO")
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        # A brand-new chat learns its folder only after its first turn has started, so the turn
        # under review is the chat's second one (the baseline is captured as that turn starts).
        chat = chat_in(leg, client, f"{token} open the app project")
        send(leg, "update src/index.ts in client and server")
        leg.wait_for(f"{SESSIONS}.then(r => r.some(([id, n]) => id === {json.dumps(chat)} && n >= 4))", 60,
                     "second turn answered")
        leg.hold(1.0)
        for name, text in EDITS.items():
            (fx / name / "src" / "index.ts").write_text(text, encoding="utf-8")
        leg.eval("""(async () => { const r = await import('/src/store/review.ts');
          r.$reviewScope.set('lastTurn'); r.revealReview(); await r.refreshReview(); return true })()""")
        leg.hold(2.0)
        refresh_review(leg)
        leg.record("turn_bases", leg.eval("""(async () => { const r = await import('/src/store/review.ts');
          return Object.keys(r.$reviewTurnBase.get()).map(k => k.split('/').pop()).sort().join(',') })()"""))
        leg.record("pane", leg.eval(PANE))
        leg.record("roots", leg.eval(ROOTS))
        leg.shot("turn")

        server.rename(fx / "server-unmounted")
        refresh_review(leg)
        leg.record("disconnected", leg.eval(ROOTS))
        leg.record("pane_disconnected", leg.eval(PANE))
        leg.shot("disconnected")

        (fx / "server-unmounted").rename(server)
        refresh_review(leg)
        if leg.eval("!!document.querySelector('[data-slot=\"review-turn-roots\"]')"):
            leg.click(selector='[data-slot="review-turn-roots"] button[aria-label="Review server"]')
            leg.wait_for(f"{PANE}.then(s => JSON.parse(s).repo === 'server')", 20, "pane on server")
            leg.hold(1.5)
        leg.record("pane_selected", leg.eval(PANE))
        leg.shot("server-selected")
    finally:
        if video:
            leg.record("video_frames", str(leg.stop_video()))
