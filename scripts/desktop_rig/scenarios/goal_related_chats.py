"""Related chats for a tracked goal, end to end: compact, open the other chat, come back, reply, lose one chat.

Each leg makes three real chats against the rig's fake model and links two of them (A, B) to one tracked
goal with the tree's own ``hermes_cli.goals.portfolio`` (the store ``hermes goals link`` writes). The leg's
config asks for out-of-place compaction, so a real ``/compress`` typed in chat A goes through the gateway
and moves the conversation to a continuation A2 with its own receipt. On A2 the scenario shoots the
composer status stack, clicks B, checks that B links back to A2 (not the closed segment), clicks back and
sends a fresh message that must get a stored reply. A DOM watcher installed before compaction latches any
resume-error toast shown at any point through both legs and the reply. Then it deletes B through the app's
own delete call, gives B's exact title to the third (unlinked) chat C, refocuses the window and shoots again: the removed
link must read Unavailable and do nothing when clicked, the renamed chat must show its new title in the
sidebar, and it must not appear in the section.

    just desktop-rig shoot scripts/desktop_rig/scenarios/goal_related_chats.py \\
        --expect "head.compacted=True" --expect "head.section_on_continuation=True" \\
        --expect "head.reached_b=True" --expect "head.b_links_continuation=True" \\
        --expect "head.back_on_continuation=True" --expect "head.reply_stored=True" \\
        --expect "head.resume_error_seen=False" --expect "head.resume_latch_survived=True" \\
        --expect "head.unavailable_after_delete=True" \\
        --expect "head.unavailable_click_stayed=True" --expect "head.imposter_listed=False" \\
        --expect "head.sidebar_shows_rename=True"

Every step also saves a numbered frame under ``<run>/shots/<leg>-frames/`` for an MP4 of the flow.
"""

import json
import os
import sqlite3
import subprocess
import time
from pathlib import Path

SECTION = "[...document.querySelectorAll('[data-slot=\"status-section\"]')].find(e => e.innerText.startsWith('Related chats'))"
SECTION_TEXT = f"({SECTION})?.innerText ?? ''"
HASH_ID = "location.hash.slice(2).split('?')[0]"
RESUME_ERROR = "document.body.innerText.includes('Resume failed') || document.body.innerText.includes('storage_unavailable')"
# Toasts clear on navigation and on a successful retry, so a final-state read can miss an error the flow showed.
# This latch watches every DOM change from install time and keeps the first hit; the page is one SPA document
# across the hash routes, so the window flag survives both legs (a lost flag means the page reloaded).
WATCH_RESUME_ERRORS = """(() => {
  if (window.__resumeErrorLatch) return true;
  const latch = window.__resumeErrorLatch = { hits: [] };
  const check = () => {
    const text = document.body.innerText;
    for (const needle of ['Resume failed', 'storage_unavailable']) {
      if (text.includes(needle) && !latch.hits.some(h => h.needle === needle)) {
        latch.hits.push({ needle, route: location.hash, at: Date.now() });
      }
    }
  };
  latch.observer = new MutationObserver(check);
  latch.observer.observe(document.body, { childList: true, subtree: true, characterData: true });
  latch.timer = setInterval(check, 100);
  check();
  return true;
})()"""
RESUME_LATCH = "window.__resumeErrorLatch ? window.__resumeErrorLatch.hits : null"
TREE = Path(__file__).resolve().parents[3]
COMPRESSION = "\ncompression:\n  in_place: false\n  protect_first_n: 1\n  protect_last_n: 2\n"


def _frame(leg, n=1, gap=0.35):
    folder = leg.out_dir / f"{leg.name}-frames"
    folder.mkdir(exist_ok=True)
    import base64
    for _ in range(n):
        index = len(list(folder.glob("*.png")))
        data = leg.cdp("Page.captureScreenshot", format="png")["data"]
        (folder / f"{index:04d}.png").write_bytes(base64.b64decode(data))
        time.sleep(gap)


def _home(leg) -> Path:
    return leg.out_dir.parent / "legs" / leg.name / "home"


def _hermes_py(leg, code: str) -> str:
    """Run *code* with this tree's interpreter against the LEG's home only (no inherited keys)."""
    home = _home(leg)
    env = {"HOME": str(home), "HERMES_HOME": str(home / ".hermes"), "PATH": os.environ.get("PATH", ""),
           "LANG": "C.UTF-8", "TMPDIR": str(leg.out_dir)}
    proc = subprocess.run([str(TREE / "scripts" / "run-in-hermes-env"), "python", "-c", code], cwd=TREE, env=env,
                          capture_output=True, text=True, timeout=180, check=False)
    if proc.returncode:
        raise RuntimeError(f"[{leg.name}] seed failed: {proc.stderr[-2000:]}")
    return proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""


def _out_of_place_compaction(leg) -> None:
    config = _home(leg) / ".hermes" / "config.yaml"
    text = config.read_text(encoding="utf-8-sig")
    if "\ncompression:" not in text:
        config.write_text(text + COMPRESSION, encoding="utf-8")


def _send(leg, text: str) -> None:
    leg.wait_for("!!document.querySelector('[contenteditable=true], textarea')", 30, "composer")
    leg.eval("(() => { const e = document.querySelector('[contenteditable=true]') || document.querySelector('textarea');"
             " e.focus(); return true })()")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.5)
    if text.startswith("/"):  # close the slash completions so Enter sends the typed command
        for kind in ("keyDown", "keyUp"):
            leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
        time.sleep(0.3)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)
    time.sleep(1.5)
    if leg.eval("(document.querySelector('[contenteditable=true]')?.innerText || '').trim().length > 0"):
        leg.click(selector='button[aria-label="Send"]')  # Enter landed before the composer took focus
    leg.wait_for("(document.querySelector('[contenteditable=true]')?.innerText || '').trim() === ''", 30, "the send")


def _replies(leg, sid: str) -> int:
    return int(_hermes_py(leg, f"""
from hermes_state import SessionDB
db = SessionDB()
print(sum(1 for m in db.get_messages({sid!r}) if m.get('role') == 'assistant'))
db.close()
"""))


def _turn(leg, sid: str, text: str) -> None:
    """Send *text* in the open chat and wait until its reply is stored."""
    before = _replies(leg, sid)
    _send(leg, text)
    deadline = time.time() + 60
    while _replies(leg, sid) <= before:
        if time.time() > deadline:
            raise RuntimeError(f"[{leg.name}] no stored reply for {text!r} in {sid}")
        time.sleep(1)


def _new_chat(leg, token: str) -> str:
    leg.goto("/")
    leg.assert_redesign_shell(timeout=120)
    for attempt in range(3):  # a cold leg can still be booting behind its welcome card
        try:
            leg.dismiss_first_run()
            break
        except RuntimeError:
            if attempt == 2:
                raise
            time.sleep(4)
    _send(leg, token)
    sid = leg.wait_for(f"(() => {{ const id = {HASH_ID}; return id && id.length > 8 ? id : null }})()", 60,
                       f"a chat for {token}")
    deadline = time.time() + 60
    while _replies(leg, sid) < 1 and time.time() < deadline:
        time.sleep(1)
    return sid


def _open(leg, sid: str) -> None:
    leg.eval(f"location.hash = {json.dumps('#/' + sid + '?profile=default')}")
    leg.wait_for(f"{HASH_ID} === {json.dumps(sid)}", 20, f"route {sid}")
    time.sleep(1.5)


def _refocus(leg) -> None:
    leg.eval("window.dispatchEvent(new Event('focus'))")
    time.sleep(1.5)


def _has(leg, sid):
    return bool(leg.eval("!!document.querySelector(" + json.dumps('[data-related-chat="' + sid + '"]') + ")"))


def _sidebar_has(leg, text: str) -> bool:
    return bool(leg.eval("[...document.querySelectorAll('[data-slot=\"row-button\"]')].some(b => b.innerText.includes("
                         + json.dumps(text) + "))"))


def _compact(leg, chat_a: str) -> str:
    """Real ``/compress`` in chat A; returns the continuation the gateway wrote (the route stays on A)."""
    _send(leg, "/compress")
    leg.wait_for("document.body.innerText.includes('Compressed:')", 120, "the compression report")
    db = _home(leg) / ".hermes" / "state.db"
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        row = conn.execute("select id from sessions where parent_session_id = ? order by started_at desc limit 1",
                           (chat_a,)).fetchone()
    if row is None:
        raise RuntimeError(f"[{leg.name}] /compress wrote no continuation of {chat_a}")
    return row[0]


def run(leg):
    is_head = not leg.name.endswith("base")
    token = f"r{int(time.time())}"
    _out_of_place_compaction(leg)
    chat_a = _new_chat(leg, f"plan {token}")
    for n in range(3):  # enough turns that compaction has a middle to summarise
        _turn(leg, chat_a, f"plan {token} step {n + 1}")
    chat_b = _new_chat(leg, f"flights {token}")
    chat_c = _new_chat(leg, f"packing {token}")
    goal = _hermes_py(leg, f"""
from hermes_state import SessionDB
from hermes_cli.goals import portfolio
db = SessionDB()
for sid, title in (({chat_a!r}, 'Plan the Lisbon trip {token}'), ({chat_b!r}, 'Book flights {token}'),
                   ({chat_c!r}, 'Packing list {token}')):
    db.set_session_title(sid, title)
db.close()
goal = portfolio.track('Lisbon in May {token}')
portfolio.link_session(goal.id, {chat_a!r})
portfolio.link_session(goal.id, {chat_b!r})
print(goal.id)
""")
    leg.record("goal_id", goal)
    leg.record("chat_a", chat_a)
    leg.record("chat_b", chat_b)
    leg.record("chat_c", chat_c)

    _open(leg, chat_a)
    _refocus(leg)
    leg.eval(WATCH_RESUME_ERRORS)  # latched from here through compaction, both legs and the reply
    _frame(leg, 3)
    chat_a2 = _compact(leg, chat_a)
    leg.record("chat_a2", chat_a2)
    chain = json.loads(_hermes_py(leg, f"""
import json
from hermes_state import SessionDB
db = SessionDB()
a, a2 = db.get_session({chat_a!r}), db.get_session({chat_a2!r})
print(json.dumps({{'a_end': a.get('end_reason'), 'a2_parent': a2.get('parent_session_id'), 'a2_title': a2.get('title')}}))
db.close()
"""))
    leg.record("chain", chain)
    leg.record("compacted", chain["a_end"] == "compression" and chain["a2_parent"] == chat_a)
    _refocus(leg)
    if is_head:
        leg.wait_for(f"({SECTION_TEXT}).includes('Book flights {token}')", 30, "related chats on the continuation")
    time.sleep(2)
    leg.record("section_on_continuation", bool(leg.eval(f"!!({SECTION})")))
    leg.record("section_text_continuation", leg.eval(SECTION_TEXT))
    _frame(leg, 4)
    leg.shot("continuation-related")
    if not is_head:
        return

    leg.click(selector=f'[data-related-chat="{chat_b}"]')
    _frame(leg, 2, gap=0.2)
    leg.wait_for(f"{HASH_ID} === {json.dumps(chat_b)}", 20, "chat B opened from the section")
    leg.wait_for("!!document.querySelector(" + json.dumps(f'[data-related-chat="{chat_a2}"]') + ")", 30,
                 "B links the continuation")
    leg.record("reached_b", leg.eval(HASH_ID) == chat_b)
    leg.record("section_text_b", leg.eval(SECTION_TEXT))
    leg.record("b_links_continuation", _has(leg, chat_a2) and not _has(leg, chat_a))
    _frame(leg, 4)
    leg.shot("chat-b-related")

    leg.click(selector=f'[data-related-chat="{chat_a2}"]')
    leg.wait_for(f"{HASH_ID} !== {json.dumps(chat_b)}", 20, "back on the plan chat")
    leg.wait_for(f"({SECTION_TEXT}).includes('This chat')", 30, "section back on the plan chat")
    return_route = leg.eval(HASH_ID)
    leg.record("return_route", return_route)
    leg.record("back_on_continuation", return_route == chat_a2)
    leg.record("resume_errors_by_return", leg.eval(RESUME_LATCH))
    leg.record("transcript_has_history", bool(leg.eval(f"document.body.innerText.includes('plan {token} step 1')"
                                                       " || document.body.innerText.includes('Compressed:')")))
    _frame(leg, 2)
    replies_before = _replies(leg, chat_a2)
    _turn(leg, chat_a2, f"back from flights {token}")
    time.sleep(1.5)
    stored = json.loads(_hermes_py(leg, f"""
import json
from hermes_state import SessionDB
db = SessionDB()
rows = [(m.get('role'), m.get('content')) for m in db.get_messages({chat_a2!r})]
db.close()
print(json.dumps(rows[-2:]))
"""))
    leg.record("last_rows_a2", stored)
    leg.record("reply_stored", _replies(leg, chat_a2) > replies_before
               and stored[0] == ["user", f"back from flights {token}"] and stored[1][0] == "assistant")
    hits = leg.eval(RESUME_LATCH)
    leg.record("resume_errors_latched", hits)
    leg.record("resume_latch_survived", hits is not None)
    leg.record("resume_error_seen", hits is None or bool(hits) or bool(leg.eval(RESUME_ERROR)))
    _frame(leg, 4)
    leg.shot("reply-after-return")

    leg.eval(f"(async () => {{ const s = await import('/src/api/sessions.ts'); return s.deleteSession({chat_b!r}) }})()")
    _hermes_py(leg, f"""
from hermes_state import SessionDB
db = SessionDB()
print(db.set_session_title({chat_c!r}, 'Book flights {token}'))
db.close()
""")
    _refocus(leg)
    leg.wait_for(f"({SECTION_TEXT}).includes('Unavailable')", 30, "the removed link marked unavailable")
    deadline = time.time() + 30
    while not _sidebar_has(leg, f"Book flights {token}") and time.time() < deadline:
        _refocus(leg)
    leg.record("sidebar_shows_rename", _sidebar_has(leg, f"Book flights {token}")
               and not _sidebar_has(leg, f"Packing list {token}"))
    text = leg.eval(SECTION_TEXT)
    leg.record("section_text_after_delete", text)
    leg.record("unavailable_after_delete", "Unavailable" in text)
    leg.record("imposter_listed", f"Book flights {token}" in text or _has(leg, chat_c))
    before = leg.eval(HASH_ID)  # the app settles the URL on the conversation's root after a turn
    leg.record("route_before_unavailable_click", before)
    leg.click(selector=f'[data-related-chat-unavailable="{chat_b}"]')
    time.sleep(1)
    leg.record("unavailable_click_stayed", leg.eval(HASH_ID) == before and before in (chat_a, chat_a2))
    _frame(leg, 6)
    leg.shot("chat-a-removed-link")
