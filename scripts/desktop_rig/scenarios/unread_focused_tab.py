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


def row_mark_dom(tag: str) -> str:
    return f"""(() => {{ const e = [...document.querySelectorAll('[data-slot="row-button"]')]
      .find(e => e.getBoundingClientRect().width > 0 && e.innerText.includes('first chat ' + {json.dumps(tag)}));
      // The mark is the row button's sibling.
      const m = e?.parentElement?.querySelector(':scope > [data-slot="session-status"]');
      return m ? m.getAttribute('data-state') : null }})()"""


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


def new_chat(leg, text: str) -> str:
    """Start a chat with *text* and return the id of the session it created. Diffed against the
    ids listed before the send, so a rig that already holds chats never hands back an old one."""
    known = {sid for sid, _ in leg.eval(SESSIONS)}
    leg.goto("/")
    time.sleep(1.5)
    send(leg, text)
    leg.wait_for(
        f"{SESSIONS}.then(r => r.some(([id]) => !{json.dumps(sorted(known))}.includes(id)))", 60, f"chat {text!r} listed"
    )
    chat = next(sid for sid, _ in leg.eval(SESSIONS) if sid not in known)
    wait_count(leg, chat, 2)
    return chat


def row_point(tag: str) -> str:
    """Centre of the visible sidebar row whose text carries *tag* (rows show the first message)."""
    return f"""(() => {{ const e = [...document.querySelectorAll('[data-slot="row-button"]')]
      .find(e => e.getBoundingClientRect().width > 0 && e.innerText.includes({json.dumps(tag)}));
      if (!e) return null; const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()"""


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    tag = f"r{int(time.time())}"
    chat_a = new_chat(leg, f"first chat {tag}")
    new_chat(leg, f"second chat {tag}")
    time.sleep(2)

    # Open A as a tab through the row menu, the way the user keeps chats open.
    leg.wait_for(f"!!{row_point('first chat ' + tag)}", 30, "chat A row")
    point = leg.eval(row_point(f"first chat {tag}"))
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
    leg.record("tab_mark_dom", leg.eval(row_mark_dom(tag)))
    leg.shot("focused-tab-after-turn")
