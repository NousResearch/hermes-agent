"""Review notes: a failed pre-send re-read and a chat switch during a slow one, on the real app.

Needs the main-process fixture, so bring the run up with it (the renderer is untouched; the
fixture wraps the Electron ``hermes:git:review:diff`` handler from outside the bundle):

    DESKTOP_RIG_ELECTRON_REQUIRE=scripts/desktop_rig/scenarios/fixtures/review_diff_gate.cjs \\
        just desktop-rig up --leg main=<base> --leg head=<ref>
    just desktop-rig shoot scripts/desktop_rig/scenarios/review_reread_guard.py --run <id> \\
        --expect "head.rejected_sent=false" --expect "head.switch_sent_anywhere=false" \\
        --expect "head.final_in_chat_a=true" --expect "head.final_has_held=false"

Flow per leg: two chats (A, B) are started from the composer. Back in A, notes go on an added
line, an added 2-line range and a deleted 2-line range in three files; the agent then rewrites
the first noted line on disk (that note turns Outdated). Then, all by real clicks:

1. The fixture rejects the read of one noted file; Send is clicked. Nothing may reach any chat
   and every note must stay queued.
2. The fixture holds one noted file's read; Send is clicked; while the read is provably in
   flight (fixture log) the user clicks chat B in the sidebar; the read is released. Nothing may
   reach chat A or chat B, and A's notes must still be there when the user clicks back to A.
3. One note is unticked and Send is clicked with no fixture rule: chat A gets exactly the ticked
   notes (read back from the leg's ``state.db`` by session id).
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from pathlib import Path

from scripts.desktop_rig.scenarios.review_notes_viewed import (
    COMMENTS,
    REVIEW,
    Recorder,
    comment,
    git,
    note_rows,
    open_file,
    refresh,
)

FILES = {
    "src/math.ts": "export function add(a, b) {\n  return a + b\n}\n",
    "src/format.ts": "export function label(n) {\n  return 'n=' + n\n}\n",
    "docs/notes.md": "# Notes\n\ndrop me\ndrop me too\nkeep me\n",
}
EDITS = {
    "src/math.ts": "export function add(a: number, b: number) {\n  return a + b\n}\n",
    "src/format.ts": "export function label(n: number) {\n  return `n=${n}`\n}\n",
    "docs/notes.md": "# Notes\n\nkeep me\n",
}
SEND = "Send comments to Hermes"
SESSIONS = "(async () => (await import('/src/store/session.ts')).$sessions.get().map(r => r.id))()"


def make_repo(leg) -> Path:
    root = Path(leg.out_dir).parent / f"repo-guard-{leg.name}"
    shutil.rmtree(root, ignore_errors=True)
    repo = root / "work"
    repo.mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    for rel, text in FILES.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "initial")
    for rel, text in EDITS.items():
        (repo / rel).write_text(text, encoding="utf-8")
    return repo


class Gate:
    """The leg's main-process fixture: ctl.json in, calls.jsonl out."""

    def __init__(self, leg):
        self.dir = Path(leg.out_dir).parent / "legs" / leg.name / "fixture"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.set()

    def set(self, **rules) -> None:
        tmp = self.dir / "ctl.json.tmp"
        tmp.write_text(json.dumps(rules), encoding="utf-8")
        tmp.replace(self.dir / "ctl.json")

    def calls(self) -> list[dict]:
        log = self.dir / "calls.jsonl"
        return [json.loads(line) for line in log.read_text(encoding="utf-8-sig").splitlines()] if log.exists() else []


def stored(leg) -> list[tuple[str, str]]:
    """(session_id, content) of every user message the leg's gateway stored, oldest first."""
    db = Path(leg.out_dir).parent / "legs" / leg.name / "home" / ".hermes" / "state.db"
    # health: allow HX015 -- the rig leg's own scratch home, read-only, never the user's state.db
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
    try:
        rows = con.execute("SELECT session_id, content FROM messages WHERE role = 'user' ORDER BY id").fetchall()
    finally:
        con.close()
    return [(sid or "", text or "") for sid, text in rows]


def review_prompts(rows: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(sid, text) for sid, text in rows if "review comments" in text]


def type_and_send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def new_chat(leg, text: str) -> str:
    known = set(leg.eval(SESSIONS))
    leg.goto("/")
    time.sleep(1.5)
    type_and_send(leg, text)
    leg.wait_for(f"{SESSIONS}.then(ids => ids.some(id => !{json.dumps(sorted(known))}.includes(id)))", 60,
                 f"chat {text!r} listed")
    chat = next(sid for sid in leg.eval(SESSIONS) if sid not in known)
    leg.wait_for("""(() => { const rows = document.querySelectorAll('[data-role="assistant"]');
        const t = rows[rows.length - 1]?.innerText.trim() ?? ''; return !!t && !t.startsWith('Waiting for') })()""",
                 90, f"reply in {text!r}")
    return chat


def click_row(leg, tag: str, chat: str) -> None:
    """Real mouse click on the sidebar row of the chat whose first message carries *tag*."""
    finder = f"""(() => {{ const e = [...document.querySelectorAll('[data-slot="row-button"]')]
      .find(e => e.getBoundingClientRect().width > 0 && e.innerText.includes({json.dumps(tag)}));
      if (!e) return null; const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()"""
    point = leg.wait_for(finder, 30, f"sidebar row {tag}")
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=1)
    leg.wait_for(f"(async () => (await import('/src/store/session.ts')).$selectedStoredSessionId.get()"
                 f" === {json.dumps(chat)})()", 30, f"chat {tag} selected")


def click_send(leg) -> bool:
    """Real mouse press on the pane's Send button; False when it is missing or disabled (no notes left)."""
    finder = f"""(() => {{ const b = [...document.querySelectorAll('[data-slot="review-pane"] button')]
      .find(b => b.innerText.trim() === {json.dumps(SEND)}); if (!b || b.disabled) return null;
      b.scrollIntoView({{block: 'center'}}); const r = b.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()"""
    try:
        point = leg.wait_for(finder, 15, "enabled Send button")
    except TimeoutError:
        return False
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=1)
    return True


def toasts(leg) -> str:
    return leg.eval("""[...document.querySelectorAll('[data-sonner-toast], [role="status"], [role="alert"]')]
        .map(e => e.innerText.trim()).filter(Boolean).join(' | ')""")


def wait_calls(gate: Gate, file: str, action: str, since: int, timeout: float = 15) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if any(c["file"] == file and c["action"] == action for c in gate.calls()[since:]):
            return True
        time.sleep(0.1)
    return False


def add_notes(leg) -> None:
    """Added line, added range, deleted range, across three files (real clicks and typing)."""
    comment(leg, "src/math.ts", "new:1", "Typed params: also export the type.")
    comment(leg, "src/format.ts", "new:1", "Return type, please.", extend_to="new:2")
    comment(leg, "docs/notes.md", "old:3", "Why drop both lines?", extend_to="old:4")


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    gate = Gate(leg)
    tag = f"g{int(time.time())}"
    chat_a = new_chat(leg, f"chat A {tag}")
    chat_b = new_chat(leg, f"chat B {tag}")
    leg.record("chat_a", chat_a)
    leg.record("chat_b", chat_b)
    click_row(leg, f"chat A {tag}", chat_a)
    time.sleep(1.0)

    repo = make_repo(leg)
    rec = Recorder(leg)
    rec.start()
    leg.eval(f"""(async () => {{ const r = {REVIEW}; r.closeReview(); r.$reviewScope.set('uncommitted');
        r.revealReview({json.dumps(str(repo))}, 'main'); return true }})()""")
    leg.wait_for(f"(async () => ({REVIEW}).$reviewFiles.get().length === 3)()", 30, "3 changed files")
    rec.hold(1.0)
    commentable = leg.eval(f"(async () => 'addReviewComment' in ({COMMENTS}))()")
    leg.record("commentable", str(bool(commentable)).lower())
    if not commentable:
        open_file(leg, "src/math.ts")
        leg.shot("pane")
        leg.record("video", rec.stop(Path(leg.out_dir) / f"{leg.name}-reread-guard.mp4"))
        return

    add_notes(leg)
    rec.hold(0.8)
    leg.shot("notes")

    # The agent rewrites the first noted line while the notes are pending.
    (repo / "src/math.ts").write_text(EDITS["src/math.ts"].replace("a: number, b: number", "a: bigint, b: bigint"),
                                      encoding="utf-8")
    open_file(leg, "src/math.ts")
    refresh(leg)
    rec.hold(1.0)
    notes = note_rows(leg)
    leg.record("notes_after_rewrite", json.dumps(notes))
    leg.record("stale_after_rewrite", json.dumps([n[0] for n in notes if n[3]]))
    leg.shot("after-rewrite")

    # 1. Rejected read of a noted file.
    base = len(stored(leg))
    mark = len(gate.calls())
    gate.set(reject=["src/format.ts"])
    leg.record("fixture_installed", str(any(c["action"] == "installed" for c in gate.calls())).lower())
    click_send(leg)
    leg.record("rejected_read_fired", str(wait_calls(gate, "src/format.ts", "reject", mark)).lower())
    rec.hold(4.0)
    leg.record("rejected_toast", toasts(leg))
    leg.record("rejected_sent", str(bool(review_prompts(stored(leg)[base:]))).lower())
    leg.record("notes_after_reject", len(note_rows(leg)))
    leg.shot("rejected-read")
    gate.set()
    if review_prompts(stored(leg)[base:]):  # let the leaked turn finish before going on
        rec.hold(8.0)

    # 2. Slow read; the user switches to chat B while it is in flight; then it returns.
    # A build that sent in step 1 has no notes left: write them again so this case stands alone.
    leg.record("renoted_for_switch", str(not note_rows(leg)).lower())
    if not note_rows(leg):
        add_notes(leg)
    base = len(stored(leg))
    mark = len(gate.calls())
    gate.set(hold=["docs/notes.md"])
    leg.record("switch_send_clicked", str(click_send(leg)).lower())
    held = wait_calls(gate, "docs/notes.md", "held", mark)
    leg.record("switch_read_in_flight", str(held).lower())
    click_row(leg, f"chat B {tag}", chat_b)
    rec.hold(1.0)
    gate.set()
    leg.record("switch_read_released", str(wait_calls(gate, "docs/notes.md", "released", mark)).lower())
    rec.hold(5.0)
    sent = review_prompts(stored(leg)[base:])
    leg.record("switch_sent_anywhere", str(bool(sent)).lower())
    leg.record("switch_sent_to", json.dumps(["A" if s == chat_a else "B" if s == chat_b else s for s, _ in sent]))
    leg.record("switch_notes_on_b", json.dumps(note_rows(leg)))
    leg.shot("switched-to-b")
    if sent:
        rec.hold(8.0)

    click_row(leg, f"chat A {tag}", chat_a)
    rec.hold(1.5)
    back = note_rows(leg)
    leg.record("notes_back_on_a", json.dumps(back))
    leg.shot("back-on-a")

    # 3. Selected only: untick the format.ts range, Send with no fixture rule.
    if not back:
        leg.record("video", rec.stop(Path(leg.out_dir) / f"{leg.name}-reread-guard.mp4"))
        return
    leg.eval("""(() => { const row = [...document.querySelectorAll('[data-slot="review-pane"] [role="checkbox"]')]
        .find(b => b.closest('div.group')?.innerText.includes('src/format.ts')); row?.click(); return !!row })()""")
    rec.hold(0.6)
    base = len(stored(leg))
    if not click_send(leg):
        leg.record("final_send_clicked", "false")
        leg.record("fixture_calls", json.dumps(gate.calls()))
        leg.record("video", rec.stop(Path(leg.out_dir) / f"{leg.name}-reread-guard.mp4"))
        return
    leg.wait_for("""(() => [...document.querySelectorAll('[data-role="user"]')].some(e => e.innerText.includes('review comments')))()""",
                 30, "batch in chat A")
    leg.wait_for("""(() => { const rows = document.querySelectorAll('[data-role="assistant"]');
        const t = rows[rows.length - 1]?.innerText.trim() ?? ''; return !!t && !t.startsWith('Waiting for') })()""",
                 90, "model reply")
    rec.hold(2.0)
    final = review_prompts(stored(leg)[base:])
    prompt = final[-1][1] if final else ""
    leg.record("final_prompt", prompt)
    leg.record("final_in_chat_a", str(bool(final) and all(s == chat_a for s, _ in final)).lower())
    leg.record("final_has_added", str("src/math.ts:1" in prompt and "outdated" in prompt).lower())
    leg.record("final_has_deleted_range", str("docs/notes.md:3-4 (old lines" in prompt).lower())
    leg.record("final_has_held", str("src/format.ts" in prompt).lower())
    leg.record("notes_after_final", json.dumps(note_rows(leg)))
    leg.record("fixture_calls", json.dumps(gate.calls()))
    leg.shot("final-sent")
    leg.record("video", rec.stop(Path(leg.out_dir) / f"{leg.name}-reread-guard.mp4"))
