r"""The context popover's memory receipt (LIFE-027): same -> memory edited -> changed, the
"Start a new chat" action, and a chat whose prompt was never recorded.

Per leg, in one continuous take (``VIDEO_DIR=<abs dir>`` records the renderer's screencast):
seed MEMORY.md (2 entries) + USER.md (1 entry) in the leg's own synthetic home, send a chat, open
the context popover (both scopes "same"), append a MEMORY.md entry off the app, send a second turn
in the same chat (a turn end refetches the receipt) and reopen it ("changed", with the fresh-chat
action), click "Start a new chat" (head only; checks the left chat gained no message), then send a
second chat, clear its stored ``system_prompt`` in the leg's state.db (a legacy row) and reopen the
popover on it ("Not recorded"). Synthetic leg homes and the fake model only::

    VIDEO_DIR=<abs dir> just desktop-rig shoot scripts/desktop_rig/scenarios/memory_snapshot_popover.py \
        --expect "head.same_ok=True" --expect "head.changed_ok=True" \
        --expect "head.fresh_ok=True" --expect "head.unknown_ok=True"
"""

import json
import os
import sqlite3
import time
from pathlib import Path

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
POPOVER = '[data-slot="context-usage-panel"]'
SECTION = '[data-slot="context-memory-snapshot"]'
CHAT_IDS = "(async () => (await import('/src/store/session.ts')).$sessions.get().map(row => row.id))()"
ACTIVE = "(async () => (await import('/src/store/session.ts')).$activeSessionId.get())()"
METER = """[...document.querySelectorAll('button[aria-haspopup="menu"]')]
    .find(b => /\\d\\s*\\/\\s*\\d|…/.test(b.innerText) && b.getBoundingClientRect().bottom > innerHeight - 60)"""
SEP = "\n§\n"


def _home(leg) -> Path:
    # shoot writes into <run dir>/shots, so the run dir is up's own "dir", never a newest-run guess.
    return leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"


def _pause(leg, seconds):
    leg.hold(seconds) if getattr(leg, "_frames", None) is not None else time.sleep(seconds)


def _key(leg, key, code, vk, text=None):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk,
                **({"text": text} if text and kind == "keyDown" else {}))
    _pause(leg, 0.3)


def _close_popover(leg):
    _key(leg, "Escape", "Escape", 27)
    leg.wait_for(f"!document.querySelector('{POPOVER}')", 10, "the popover to close")


def _open_popover(leg, expect_section: bool):
    _key(leg, "Escape", "Escape", 27)
    leg.wait_for(f"!!({METER})", 30, "the context meter")
    leg.eval(f"({METER}).click()")
    leg.wait_for(f"!!document.querySelector('{POPOVER}')", 15, "the context popover")
    if expect_section:  # wait for the receipt to land, not its "Checking memory…" placeholder
        leg.wait_for(f"""(() => {{ const s = document.querySelector('{SECTION}');
            return !!s && !!s.querySelector('[data-testid="memory-snapshot-memory"]') }})()""", 30, "the memory receipt")
    _pause(leg, 1.5)


def _scope_states(leg):
    return leg.eval(f"""[...document.querySelectorAll('{SECTION} [data-testid^="memory-snapshot-"]')]
        .map(li => [li.dataset.testid.replace('memory-snapshot-', ''), li.dataset.status, li.innerText.replace(/\\s+/g, ' ')])""")


def _send(leg, text, new_chat: bool, creates: bool | None = None):
    before = leg.eval(CHAT_IDS)
    creates = new_chat if creates is None else creates
    if new_chat:
        leg.eval("document.querySelector('.portal-new-session-main').click()")
    leg.wait_for(f"!!{VISIBLE}", 30, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.cdp("Input.insertText", text=text)
    _pause(leg, 0.6)
    _key(leg, "Enter", "Enter", 13, "\r")
    created = None
    if creates:
        created = leg.wait_for(
            f"(async () => (await {CHAT_IDS}).find(id => !{json.dumps(before)}.includes(id)))()", 30, "the new chat")
    try:  # the fake model can finish before the first poll
        leg.wait_for("(async () => (await import('/src/store/session.ts')).$busy.get())()", 5, "turn start")
    except TimeoutError:
        pass
    leg.wait_for("(async () => !(await import('/src/store/session.ts')).$busy.get())()", 60, "turn complete")
    _pause(leg, 1.0)
    return created


def _db(leg):
    return sqlite3.connect(_home(leg) / "state.db", timeout=10)


def _message_count(leg, session_id):
    with _db(leg) as db:
        return db.execute("SELECT count(*) FROM messages WHERE session_id = ?", (session_id,)).fetchone()[0]


def _open_chat(leg, session_id):
    leg.eval(f"location.hash = {json.dumps('#/' + session_id + '?profile=default')}")
    leg.wait_for(f"(async () => (await {ACTIVE}) !== null)()", 20, "an active chat")
    _pause(leg, 1.5)


def _scenario(leg, head: bool, token: str):
    memories = _home(leg) / "memories"
    # Chat A: loads the seeded memory into its prompt.
    chat_a = _send(leg, f"Plan a weekend trip to Lisbon ({token})", new_chat=True)
    leg.record("chat_a", chat_a)
    _open_popover(leg, head)
    leg.record("same_section", leg.dom_text(SECTION))
    same = _scope_states(leg)
    leg.record("same_scopes", json.dumps(same))
    leg.record("same_ok", [s[1] for s in same] == ["same", "same"] and not leg.dom_text(f"{SECTION} button"))
    leg.shot("1-same")
    _pause(leg, 1.0)
    _close_popover(leg)

    # Memory edited outside this chat (a new MEMORY.md entry), then a turn ends in the same chat.
    with (memories / "MEMORY.md").open("a", encoding="utf-8") as fh:
        fh.write(SEP + "User prefers aisle seats on short flights.")
    leg.record("memory_entries_now", (memories / "MEMORY.md").read_text(encoding="utf-8-sig").count(SEP) + 1)
    _pause(leg, 1.0)
    _send(leg, f"Add a day trip to Sintra ({token})", new_chat=False)
    _open_popover(leg, head)
    leg.record("changed_section", leg.dom_text(SECTION))
    changed = _scope_states(leg)
    leg.record("changed_scopes", json.dumps(changed))
    section = leg.dom_text(SECTION) or ""
    leg.record("changed_ok", [s[1] for s in changed] == ["changed", "same"] and "2 entries · now 3 entries" in section
               and "Start a new chat" in section)
    leg.shot("2-changed")
    _pause(leg, 1.5)

    # The fresh-chat action: opens an empty draft and touches nothing in the chat left behind.
    if head:
        before_msgs = _message_count(leg, chat_a)
        ids_before = leg.eval(CHAT_IDS)
        leg.click("Start a new chat")
        leg.wait_for(f"(async () => (await {ACTIVE}) !== {json.dumps(chat_a)})()", 15, "focus to leave chat A")
        leg.wait_for(f"!!{VISIBLE}", 15, "the new chat composer")
        _pause(leg, 2.0)
        state = leg.eval(f"""(async () => ({{ active: await {ACTIVE}, hash: location.hash,
            composer: ({VISIBLE})?.innerText.trim() ?? null,
            popover: !!document.querySelector('{POPOVER}') }}))()""")
        leg.record("fresh_state", json.dumps(state))
        leg.record("fresh_ok", state["active"] is None and state["composer"] == "" and not state["popover"]
                   and _message_count(leg, chat_a) == before_msgs and leg.eval(CHAT_IDS) == ids_before)
        leg.shot("3-new-chat")
    else:
        _close_popover(leg)
        leg.record("fresh_ok", None)

    # Chat B: a stored row without a prompt (legacy session) reads "Not recorded", never "None".
    chat_b = _send(leg, f"Draft a packing list ({token})", new_chat=not head, creates=True)
    leg.record("chat_b", chat_b)
    with _db(leg) as db:
        # The prompt is content-addressed (``system_prompt_hash`` -> ``system_prompts``); a legacy
        # row has neither column.
        cleared = db.execute("UPDATE sessions SET system_prompt = NULL, system_prompt_hash = NULL WHERE id = ?",
                             (chat_b,)).rowcount
    leg.record("cleared_rows", cleared)
    _open_chat(leg, chat_a)
    _open_chat(leg, chat_b)
    _open_popover(leg, head)
    leg.record("unknown_section", leg.dom_text(SECTION))
    unknown = _scope_states(leg)
    leg.record("unknown_scopes", json.dumps(unknown))
    section = leg.dom_text(SECTION) or ""
    leg.record("unknown_ok", cleared == 1 and [s[1] for s in unknown] == ["unknown", "unknown"]
               and "Not recorded" in section and "Start a new chat" not in section)
    leg.shot("4-not-recorded")
    _pause(leg, 2.0)
    _close_popover(leg)


def run(leg):
    head = leg.name.endswith("head")
    token = f"r{int(time.time())}"
    memories = _home(leg) / "memories"
    memories.mkdir(parents=True, exist_ok=True)
    (memories / "MEMORY.md").write_text(SEP.join([
        "Project Atlas ships on Fridays.", "Use metric units in trip plans."]), encoding="utf-8")
    (memories / "USER.md").write_text("Name: Sam. Based in Porto.", encoding="utf-8")

    _key(leg, "Escape", "Escape", 27)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell(timeout=120)
    leg.eval("""(async () => { const p = await import('/src/store/statusbar-prefs.ts');
        p.setStatusbarItemVisible('context-usage', true);
        (await import('/src/store/portal-status-bar.ts')).setPortalStatusBarOpen(true) })()""")
    time.sleep(1.0)

    video = os.environ.get("VIDEO_DIR")
    if video:
        leg.start_video(Path(video) / f"{leg.name}-{token}")
    try:
        _pause(leg, 1.0)
        _scenario(leg, head, token)
    finally:
        if video:
            leg.record("video_frames", str(leg.stop_video()))
