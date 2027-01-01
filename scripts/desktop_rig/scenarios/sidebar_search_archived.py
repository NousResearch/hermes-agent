"""Sidebar search with archived chats (HADESK-792).

Creates four chats sharing a per-run token, archives the first two, then searches the token
with the Archived filter off and again with it on. Records each leg's result order (``A`` =
active, ``X`` = archived, top to bottom) and how many rows wear the Archived tag:

    just desktop-rig shoot scripts/desktop_rig/scenarios/sidebar_search_archived.py \\
        --expect "head.order_archived_off=A,A,X,X" --expect "head.tags_archived_off=2" \\
        --expect "head.tags_archived_on=0"
"""

import json
import time

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

ROWS = """(() => [...document.querySelectorAll('.portal-session-row')]
  .filter(e => e.getBoundingClientRect().width > 0 && e.innerText.includes(%s))
  .map(e => ({ text: e.innerText, archived: e.getAttribute('data-archived'),
    tag: !!e.querySelector('[data-slot="session-archived-tag"]'),
    opacity: getComputedStyle(e.querySelector('[data-slot="session-title"]')).opacity,
    color: getComputedStyle(e.querySelector('[data-slot="session-title"]')).color })))()"""


def send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def new_chat(leg, text: str) -> str:
    """Start a chat with *text*; return the id it created (diffed against the ids listed before)."""
    known = {sid for sid, _ in leg.eval(SESSIONS)}
    leg.goto("/")
    time.sleep(1.5)
    send(leg, text)
    leg.wait_for(
        f"{SESSIONS}.then(r => r.some(([id]) => !{json.dumps(sorted(known))}.includes(id)))", 60, f"chat {text!r} listed"
    )
    chat = next(sid for sid, _ in leg.eval(SESSIONS) if sid not in known)
    leg.wait_for(
        f"{SESSIONS}.then(r => r.some(([id, n]) => id === {json.dumps(chat)} && n >= 2))", 60, f"{chat} answered"
    )
    return chat


SEARCH_INPUT = """[...document.querySelectorAll('.portal-sidebar input')]
  .find(e => e.getBoundingClientRect().width > 0 && /search/i.test(e.getAttribute('aria-label') || ''))"""


def search(leg, text: str) -> None:
    if not leg.eval(f"!!{SEARCH_INPUT}"):
        leg.click(selector='.portal-sidebar button[aria-label="Search chats"]')
    leg.wait_for(f"!!{SEARCH_INPUT}", 20, "the search field")
    leg.eval(f"{SEARCH_INPUT}.focus()")
    leg.cdp("Input.insertText", text=text)


def show_archived(leg, on: bool) -> None:
    leg.eval(
        f"(async () => {{ (await import('/src/store/layout.ts')).setSidebarShowArchived({json.dumps(on)}); return true }})()"
    )


def reload(leg) -> None:
    """Reload the renderer so the session list reads the archive flags back from the backend."""
    leg.eval("window.__rigReload = true; setTimeout(() => location.reload(), 50); true")
    ready = """typeof window.__rigReload === 'undefined' && !!document.querySelector('[data-slot="global-nav"]')"""
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            if leg.eval(ready):
                break
        except RuntimeError:  # the old document's context is torn down mid-reload
            pass
        time.sleep(0.5)
    else:
        raise TimeoutError("renderer reload")
    time.sleep(4)


def read(leg, tok: str, label: str) -> None:
    rows = leg.eval(ROWS % json.dumps(tok))
    leg.record(f"order_{label}", ",".join("X" if "archived" in r["text"] else "A" for r in rows))
    leg.record(f"tags_{label}", sum(r["tag"] for r in rows))
    leg.record(f"rows_{label}", rows)


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    tok = f"r{int(time.time())}"
    # The archived chats are started first, so the search's own hit order lists them on top.
    archived = [new_chat(leg, f"Budget {tok} archived {name}") for name in ("one", "two")]
    for name in ("active one", "active two"):
        new_chat(leg, f"Budget {tok} {name}")
    for sid in archived:
        leg.eval(
            f"(async () => (await import('/src/api/sessions.ts')).setSessionArchived({json.dumps(sid)}, true))()"
        )
    leg.goto("/")
    reload(leg)
    leg.dismiss_first_run()
    leg.assert_redesign_shell()

    show_archived(leg, False)
    search(leg, tok)
    leg.wait_for(f"({ROWS % json.dumps(tok)}).length >= 4", 30, "four matches")
    time.sleep(1.5)
    read(leg, tok, "archived_off")
    leg.assert_redesign_shell()
    leg.shot("search-archived-off")

    show_archived(leg, True)
    leg.wait_for(f"({ROWS % json.dumps(tok)}).length === 2", 30, "two archived matches")
    time.sleep(1.5)
    read(leg, tok, "archived_on")
    leg.assert_redesign_shell()
    leg.shot("search-archived-on")
    show_archived(leg, False)
