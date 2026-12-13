"""Unread dot on the chat open in the focused tab.

Chat A is opened as a tab (sidebar row > Open in new tab) while chat B stays the main
selection, then a turn runs in A's tab. Records A's sidebar mark after the session list
refreshes: a chat the user is reading must not show the unread dot.

    just desktop-rig shoot scripts/desktop_rig/scenarios/unread_focused_tab.py \\
        --expect "head.tab_mark=idle"
"""

import json
import time

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

FOCUS = """(async () => { const f = await import('/src/store/session-focus.ts');
  const s = await import('/src/store/session.ts');
  return [s.$selectedStoredSessionId.get(), f.$focusedStoredSessionId.get()] })()"""


def mark_of(session_id: str) -> str:
    return f"""(async () => {{ const d = await import('/src/store/session-dot-state.ts');
      return d.$sessionDotStateById.get()[{json.dumps(session_id)}] ?? 'idle' }})()"""


def row_mark_dom(index: int) -> str:
    return f"""(() => {{ const m = [...document.querySelectorAll('[data-slot="session-status"]')]
      .filter(e => e.getBoundingClientRect().width > 0)[{index}]; return m ? m.getAttribute('data-state') : null }})()"""


def send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def wait_count(leg, session_id: str, at_least: int, timeout: float = 60) -> None:
    leg.wait_for(
        f"""(async () => {{ const s = await import('/src/store/session.ts');
          const r = s.$sessions.get().find(r => r.id === {json.dumps(session_id)}); return !!r && r.message_count >= {at_least} }})()""",
        timeout,
        f"{session_id} reaching {at_least} messages",
    )


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    leg.goto("/")
    time.sleep(1.5)
    send(leg, "first chat")
    leg.wait_for(f"{SESSIONS}.then(r => r.length >= 1)", 60, "chat A listed")
    chat_a = leg.eval(SESSIONS)[0][0]
    wait_count(leg, chat_a, 2)

    leg.goto("/")
    time.sleep(1.5)
    send(leg, "second chat")
    leg.wait_for(f"{SESSIONS}.then(r => r.length >= 2)", 60, "chat B listed")
    chat_b = next(sid for sid, _ in leg.eval(SESSIONS) if sid != chat_a)
    wait_count(leg, chat_b, 2)
    time.sleep(2)

    # Open A as a tab through the row menu, the way the user keeps chats open.
    point = leg.eval(
        """(() => { const rows = [...document.querySelectorAll('[data-slot="session-status"]')]
          .filter(e => e.getBoundingClientRect().width > 0); const e = rows[1]?.closest('[data-slot="row-button"]') ?? rows[1];
          const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] })()"""
    )
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="right", clickCount=1)
    time.sleep(0.6)
    leg.click("Open in new tab")
    leg.wait_for(f"{FOCUS}.then(([s, f]) => f === {json.dumps(chat_a)})", 30, "tab A focused")
    leg.record("selected_focused_before_turn", leg.eval(FOCUS))
    before = dict(leg.eval(SESSIONS))[chat_a]

    # A turn in the tab the user is reading (a background-process notice does the same).
    send(leg, "turn in the tab")
    wait_count(leg, chat_a, before + 2)
    time.sleep(4)  # let the session list refresh land

    leg.record("chat_a", chat_a)
    leg.record("selected_focused_after_turn", leg.eval(FOCUS))
    leg.record("tab_mark", leg.eval(mark_of(chat_a)))
    leg.record("sidebar_marks_dom", [leg.eval(row_mark_dom(i)) for i in range(2)])
    leg.shot("focused-tab-after-turn")
