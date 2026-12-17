"""Move several sidebar search results into one project, then undo.

Six chats share a per-run token; one of them is mid-turn (its message carries `[slow:N]`, which the
rig's fake model answers only after N seconds). The scenario searches the token, turns on Select,
checks five chats (the busy one included) and leaves the sixth unchecked, previews a move into
`Launch`, moves, then undoes. After each step it reads every chat's stored project from the leg's
own state.db:

    just desktop-rig up --leg base=origin/main --leg head=$PWD
    just desktop-rig shoot scripts/desktop_rig/scenarios/search_move.py \\
        --expect "head.moved=4" --expect "head.busy_project=-" --expect "head.unchecked_project=-" \\
        --expect "head.after_undo=-,-,-,-,A,-" --expect "head.retained_rows=4" \\
        --expect "head.dialog_held=True" --expect "head.five_after_undo=A"

Review cases ride along: chat five starts in project `Alpha` and its row is dropped from the
sidebar stores right before the move (an older chat found only through search), so Undo must put it
back in Alpha; the query is narrowed after checking (checked chats that leave the results stay listed
and removable); Escape and Cancel are pressed while the writes run (the dialog must stay).

Set ``RIG_FRAMES=1`` to also save a frame every ~0.3 s for a video of the whole flow.
"""

import base64
import json
import os
import sqlite3
import time
from pathlib import Path

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count, r.title || r.preview || '']) })()"""

SEARCH_INPUT = """[...document.querySelectorAll('.portal-sidebar input')]
  .find(e => e.getBoundingClientRect().width > 0 && /search/i.test(e.getAttribute('aria-label') || ''))"""

SELECT_ROWS = """(() => [...document.querySelectorAll('[data-slot="search-select-row"]')]
  .map(e => [e.innerText.split('\\n')[0], e.querySelector('[role="checkbox"]').getAttribute('data-state')]))()"""

PLAN = """(() => [...document.querySelectorAll('[data-slot="search-move-item"]')]
  .map(e => [e.innerText.split('\\n')[0], e.getAttribute('data-status')]))()"""


class Frames:
    def __init__(self, leg):
        self.leg, self.n = leg, 0
        self.dir = Path(leg.out_dir) / f"{leg.name}-frames"
        self.on = os.environ.get("RIG_FRAMES") == "1"
        if self.on:
            self.dir.mkdir(parents=True, exist_ok=True)

    def take(self, seconds: float = 0.0) -> None:
        end = time.monotonic() + seconds
        while True:
            if self.on:
                data = self.leg.cdp("Page.captureScreenshot", format="png")["data"]
                (self.dir / f"{self.n:05d}.png").write_bytes(base64.b64decode(data))
                self.n += 1
            if time.monotonic() >= end:
                return
            time.sleep(0.3)


def rpc(leg, method: str, params: dict):
    return leg.eval(
        "(async () => (await import('/src/store/gateway.ts')).requestGatewayForProfile("
        f"'default', {json.dumps(method)}, {json.dumps({**params, 'profile': 'default'})}))()"
    )


def state_db(leg) -> Path:
    return Path(leg.out_dir).parent / "legs" / leg.name / "home" / ".hermes" / "state.db"


def stored_projects(leg, ids: list) -> list:
    """Each chat's stored project id ('-' when it is in none), read from the leg's own database."""
    # health: allow HX015 -- a rig leg's scratch state.db, opened read-only after the turns it reads
    conn = sqlite3.connect(f"file:{state_db(leg)}?mode=ro", uri=True)
    try:
        rows = dict(conn.execute(
            f"SELECT id, project_id FROM sessions WHERE id IN ({','.join('?' * len(ids))})", ids).fetchall())
    finally:
        conn.close()
    return [rows.get(i) or "-" for i in ids]


def send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def new_chat(leg, text: str, answered: bool = True) -> str:
    known = {sid for sid, _, _ in leg.eval(SESSIONS)}
    leg.goto("/")
    time.sleep(1.5)
    send(leg, text)
    need = 2 if answered else 1
    leg.wait_for(
        f"{SESSIONS}.then(r => r.some(([id, n]) => !{json.dumps(sorted(known))}.includes(id) && n >= {need}))",
        90, "the chat was stored",
    )
    return next(sid for sid, _, _ in leg.eval(SESSIONS) if sid not in known)


def run(leg):
    frames = Frames(leg)
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()

    tok = f"q{int(time.time())}"
    folder = Path(leg.out_dir).parent / "ux15-data" / leg.name / tok
    folder.mkdir(parents=True, exist_ok=True)
    for project in rpc(leg, "projects.list", {})["projects"]:
        if project["name"] == "Launch":
            rpc(leg, "projects.delete", {"id": project["id"]})
    launch = rpc(leg, "projects.create", {"name": "Launch", "folders": [str(folder)]})["project"]
    leg.record("launch_created", bool(launch))

    names = ["one", "two", "three", "four", "five", "six"]
    ids = []
    for name in names:
        busy = name == "three"
        text = f"Plan {tok} {name}" + (" [slow:240]" if busy else "")
        ids.append(new_chat(leg, text, answered=not busy))
    for project in rpc(leg, "projects.list", {})["projects"]:
        if project["name"] == "Alpha":
            rpc(leg, "projects.delete", {"id": project["id"]})
    alpha = rpc(leg, "projects.create", {"name": "Alpha"})["project"]
    leg.eval(f"""(async () => (await import('/src/api/sessions.ts')).setSessionProjectMembershipRemote(
        {json.dumps(ids[4])}, {{ project_id: {json.dumps(alpha["id"])}, state: 'assigned' }}, 'default'))()""")
    leg.record("five_before", "A" if stored_projects(leg, [ids[4]])[0] == alpha["id"] else "-")

    def label(p):
        return "L" if p == launch["id"] else "A" if p == alpha["id"] else p

    leg.goto("/")
    frames.take(1.0)

    if not leg.eval(f"!!{SEARCH_INPUT}"):
        leg.click(selector='.portal-sidebar button[aria-label="Search chats"]')
    leg.wait_for(f"!!{SEARCH_INPUT}", 20, "the search field")
    leg.eval(f"(() => {{ const e = {SEARCH_INPUT}; e.focus(); e.select(); return true }})()")
    for ch in tok:
        leg.cdp("Input.insertText", text=ch)
        frames.take()
    frames.take(2.0)
    leg.record("select_bar", leg.eval("!!document.querySelector('[data-slot=\"search-select-bar\"] button')"))
    leg.shot("search-results")
    if not leg.eval("!!document.querySelector('[data-slot=\"search-select-bar\"] button')"):
        return

    leg.eval("document.querySelector('[data-slot=\"search-select-bar\"] button').click()")
    leg.wait_for("document.querySelectorAll('[data-slot=\"search-select-row\"]').length >= 6", 20, "the checklist")
    frames.take(0.6)
    for name in names[:5]:
        leg.eval(f"""(() => [...document.querySelectorAll('[data-slot="search-select-row"]')]
            .find(e => e.innerText.includes('{tok} {name}'))
            .querySelector('[role="checkbox"]').click())()""")
        frames.take(0.3)
    leg.record("checked", [state for _, state in leg.eval(SELECT_ROWS)])
    leg.record("busy_marked", leg.eval(f"""(() => [...document.querySelectorAll('[data-slot="search-select-row"]')]
        .find(e => e.innerText.includes('{tok} three')).innerText.includes('Working'))()"""))
    leg.shot("checked")

    # Narrow the query: four checked chats leave the results.
    def type_query(text):
        leg.eval(f"(() => {{ const e = {SEARCH_INPUT}; e.focus(); e.select(); return true }})()")
        leg.cdp("Input.insertText", text=text)

    type_query(f"{tok} one")
    leg.wait_for("""document.querySelectorAll('[data-slot="search-select-agent"] [data-slot="search-select-row"]').length === 1""", 20, "the narrowed results")
    frames.take(1.5)
    leg.record("tray_narrowed", leg.eval("""document.querySelector('[data-slot="search-select-tray"] [role="status"]').innerText"""))
    leg.record("retained_rows", leg.eval("""document.querySelectorAll('[data-slot="search-select-retained"] [data-slot="search-select-row"]').length"""))
    leg.shot("narrowed")
    type_query(tok)
    leg.wait_for("""document.querySelectorAll('[data-slot="search-select-agent"] [data-slot="search-select-row"]').length >= 6""", 20, "the full results")
    leg.record("checked_after_query", [state for _, state in leg.eval(SELECT_ROWS)])
    frames.take(1.0)

    leg.eval("""[...document.querySelectorAll('[data-slot="search-select-tray"] button')].at(-1).click()""")
    leg.wait_for("!!document.querySelector('[data-slot=\"search-move-dialog\"]')", 20, "the move dialog")
    leg.eval("""[...document.querySelectorAll('[data-slot="search-move-targets"] label')]
        .find(e => e.innerText.includes('Launch')).querySelector('input').click()""")
    leg.wait_for("document.querySelectorAll('[data-slot=\"search-move-item\"]').length === 5", 20, "the preview")
    frames.take(1.2)
    leg.record("preview", leg.eval(PLAN))
    leg.record("before", stored_projects(leg, ids))
    leg.shot("preview")

    # Chat five's row leaves every sidebar store (an older chat found only through search), then Move;
    # Escape and Cancel are pressed while the writes run.
    held = leg.eval(f"""(async () => {{
        const id = {json.dumps(ids[4])}
        const s = await import('/src/store/session.ts')
        const p = await import('/src/store/portal-projects.ts')
        const drop = r => r.id !== id
        s.$sessions.set(s.$sessions.get().filter(drop))
        p.$portalProjectSessions.set(Object.fromEntries(Object.entries(p.$portalProjectSessions.get()).map(([k, v]) =>
          [k, {{ ...v, sessions: v.sessions?.filter(drop), shelfSessions: v.shelfSessions?.filter(drop) }}])))
        const dialog = () => document.querySelector('[data-slot="search-move-dialog"]')
        const buttons = () => [...dialog().querySelectorAll('button')]
        buttons().find(e => /Move \\d/.test(e.innerText)).click()
        await new Promise(r => setTimeout(r, 0))
        document.activeElement.dispatchEvent(new KeyboardEvent('keydown', {{ bubbles: true, key: 'Escape', code: 'Escape' }}))
        await new Promise(r => setTimeout(r, 0))
        dialog()?.querySelectorAll('button') && buttons().find(e => e.innerText === 'Cancel')?.click()
        await new Promise(r => setTimeout(r, 50))
        return !!dialog()
    }})()""")
    leg.record("dialog_held", held)
    frames.take(0.5)
    if not held:
        time.sleep(4)
        after = stored_projects(leg, ids)
        leg.record("after_move", ",".join(label(p) for p in after))
        leg.record("moved", sum(1 for p in after if p == launch["id"]))
        leg.shot("dismissed-mid-move")
        frames.take(1.0)
        return
    leg.wait_for("""[...document.querySelectorAll('[data-slot="search-move-item"]')]
        .some(e => e.getAttribute('data-status') === 'moved')""", 30, "the results")
    frames.take(1.5)
    results = leg.eval(PLAN)
    leg.record("results", results)
    leg.record("moved", sum(1 for _, status in results if status == "moved"))
    after = stored_projects(leg, ids)
    leg.record("after_move", ",".join(label(p) for p in after))
    leg.record("busy_project", after[2])
    leg.record("unchecked_project", after[5])
    leg.shot("moved")

    leg.eval("""[...document.querySelectorAll('[data-slot="search-move-dialog"] button')]
        .find(e => e.innerText.startsWith('Undo')).click()""")
    leg.wait_for("""[...document.querySelectorAll('[data-slot="search-move-item"]')]
        .some(e => e.innerText.includes('Moved back'))""", 30, "the undo")
    frames.take(1.5)
    leg.record("undo_texts", leg.eval("""[...document.querySelectorAll('[data-slot="search-move-item"]')]
        .map(e => e.innerText.replace(/\\n/g, ' | '))"""))
    after_undo = stored_projects(leg, ids)
    leg.record("after_undo", ",".join(label(p) for p in after_undo))
    leg.record("five_after_undo", label(after_undo[4]))
    leg.shot("undone")
    leg.eval("""[...document.querySelectorAll('[data-slot="search-move-dialog"] button')]
        .find(e => e.innerText === 'Done').click()""")
    frames.take(1.5)
