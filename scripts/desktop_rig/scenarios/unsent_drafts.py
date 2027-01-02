"""Unsent drafts: the sidebar tag and the command palette list.

Two chats are started; a message is typed into chat A and left unsent, then chat B is opened.
Records A's sidebar tag, the palette's "Unsent drafts" row and page, and what selecting the
draft opens (the chat, with the text still in its composer).

    just desktop-rig shoot scripts/desktop_rig/scenarios/unsent_drafts.py \\
        --expect "head.row_tag=Draft" --expect "head.page_rows_match=True" --expect "head.opened_with_draft=True"
"""

import json
import time

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

SELECTED = """(async () => { const s = await import('/src/store/session.ts');
  return s.$selectedStoredSessionId.get() })()"""

PALETTE_ROWS = """[...document.querySelectorAll('[cmdk-item]')].map(e => e.innerText.replace(/\\s+/g, ' ').trim())"""

FOCUSED = """(async () => { const f = await import('/src/store/session-focus.ts');
  return f.$focusedStoredSessionId.get() })()"""

SELECTED_ROW = """document.querySelector('[cmdk-item][data-selected=true]')?.innerText.replace(/\\s+/g, ' ').trim() ?? null"""

COMPOSER_TEXT = """[...document.querySelectorAll('[data-slot="composer-rich-input"]')]
  .filter(e => e.getBoundingClientRect().width > 0).map(e => e.innerText.trim()).join(' | ')"""


def key(leg, name: str, code: str, vk: int, modifiers: int = 0) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=name, code=code, windowsVirtualKeyCode=vk, modifiers=modifiers)


def send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=text)
    key(leg, "Enter", "Enter", 13)


def new_chat(leg, text: str) -> str:
    known = {sid for sid, _ in leg.eval(SESSIONS)}
    leg.goto("/")
    time.sleep(1.5)
    send(leg, text)
    leg.wait_for(
        f"{SESSIONS}.then(r => r.some(([id, n]) => !{json.dumps(sorted(known))}.includes(id) && n >= 2))",
        60,
        f"chat {text!r} answered",
    )
    return next(sid for sid, _ in leg.eval(SESSIONS) if sid not in known)


def row_point(tag: str) -> str:
    return f"""(() => {{ const e = [...document.querySelectorAll('[data-slot="row-button"]')]
      .find(e => e.getBoundingClientRect().width > 0 && e.innerText.includes({json.dumps(tag)}));
      if (!e) return null; e.scrollIntoView({{ block: 'center' }});
      const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()"""


def row_state(tag: str) -> str:
    """The Draft tag and the accessible name of the sidebar row carrying *tag*."""
    return f"""(() => {{ const e = [...document.querySelectorAll('[data-slot="row-button"]')]
      .find(e => e.getBoundingClientRect().width > 0 && e.innerText.includes({json.dumps(tag)}));
      const row = e?.closest('.portal-session-row');
      const t = row?.querySelector('[data-slot="session-draft-tag"]');
      return {{ tag: t ? t.innerText.trim() : null, name: e?.getAttribute('aria-label') ?? null }} }})()"""


def click_row(leg, tag: str) -> None:
    leg.wait_for(f"!!{row_point(tag)}", 30, f"row {tag}")
    x, y = leg.eval(row_point(tag))
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    key(leg, "Escape", "Escape", 27)
    tag = f"r{int(time.time())}"
    draft = f"Unsent follow-up {tag}: also check the Windows path handling"
    chat_a = new_chat(leg, f"first chat {tag}")
    chat_b = new_chat(leg, f"second chat {tag}")

    # Type into A and walk away without sending.
    click_row(leg, f"first chat {tag}")
    leg.wait_for(f"{SELECTED}.then(s => s === {json.dumps(chat_a)})", 30, "chat A open")
    time.sleep(1)
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=draft)
    time.sleep(2)  # the composer saves drafts on a debounce
    click_row(leg, f"second chat {tag}")
    leg.wait_for(f"{SELECTED}.then(s => s === {json.dumps(chat_b)})", 30, "chat B open")
    time.sleep(1.5)

    state = leg.eval(row_state(f"first chat {tag}"))
    leg.record("row_tag", state["tag"])
    leg.record("row_name", state["name"])
    leg.shot("sidebar-draft-tag")

    # Ctrl+K, then the palette's own row.
    key(leg, "k", "KeyK", 75, modifiers=2)
    leg.wait_for("document.querySelectorAll('[cmdk-item]').length > 0", 30, "palette open")
    time.sleep(0.8)
    root_rows = leg.eval(PALETTE_ROWS)
    leg.record("root_drafts_row", next((r for r in root_rows if "Unsent drafts" in r), None))
    leg.shot("palette-root")
    if not any("Unsent drafts" in r for r in root_rows):
        leg.record("page_rows_match", False)
        leg.record("opened_with_draft", False)
        key(leg, "Escape", "Escape", 27)
        return

    for _ in range(40):
        if "Unsent drafts" in (leg.eval(SELECTED_ROW) or ""):
            break
        key(leg, "ArrowDown", "ArrowDown", 40)
        time.sleep(0.1)
    key(leg, "Enter", "Enter", 13)
    time.sleep(1)
    page_rows = leg.eval(PALETTE_ROWS)
    leg.record("page_rows", page_rows)
    leg.record("page_rows_match", any(f"Unsent follow-up {tag}" in r for r in page_rows))
    leg.shot("palette-drafts-page")

    for _ in range(20):
        if f"Unsent follow-up {tag}" in (leg.eval(SELECTED_ROW) or ""):
            break
        key(leg, "ArrowDown", "ArrowDown", 40)
        time.sleep(0.1)
    key(leg, "Enter", "Enter", 13)
    # A palette pick opens the chat beside what is loaded (focused tab), as the sidebar does.
    leg.wait_for(f"{FOCUSED}.then(s => s === {json.dumps(chat_a)})", 30, "draft's chat opened")
    time.sleep(1.5)
    composer = leg.eval(COMPOSER_TEXT)
    leg.record("composer_text", composer)
    leg.record("opened_with_draft", draft in composer)
    leg.shot("draft-chat-opened")
