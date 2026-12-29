"""Ask Hermes from the command palette and the settings search.

Records what the last palette row is with and without a match, whether a chat can still be opened by
typing its title and pressing Enter at once, and what choosing the row does: one new chat with the
typed text as its first message, the open chat and its unsent draft left alone. The model is the
rig's scripted one:

    just desktop-rig shoot scripts/desktop_rig/scenarios/palette_ask_hermes.py \\
        --expect "head.no_match_marked=Ask Hermes: “stop showing thinking”" --expect "head.asked_reply=True"
"""

import json
import time

ASK = "Ask Hermes"
NO_MATCH = "stop showing thinking"
ROWS = """[...document.querySelectorAll('[role=dialog] [cmdk-item]')].map(e => e.innerText.split('\\n')[0])"""
MARKED = """(document.querySelector('[role=dialog] [cmdk-item][aria-selected="true"]')?.innerText ?? '').split('\\n')[0]"""
SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => r.id) })()"""
FOCUSED = """(async () => { const f = await import('/src/store/session-focus.ts');
  return f.$focusedStoredSessionId.get() })()"""
MESSAGES = """(async () => { const s = await import('/src/store/session-states.ts');
  const state = Object.values(s.$sessionStates.get()).find(v => v.storedSessionId === %s);
  return (state?.messages ?? []).map(m => [m.role, m.parts.filter(p => p.type === 'text').map(p => p.text).join('')]) })()"""
COMPOSER = """[...document.querySelectorAll('[data-slot="composer-rich-input"]')]
  .find(e => e.getBoundingClientRect().width > 0)"""


def key(leg, name: str, code: int, modifiers: int = 0) -> None:
    for kind in ("rawKeyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=name, code=name if len(name) > 1 else f"Key{name.upper()}",
                windowsVirtualKeyCode=code, modifiers=modifiers)


def enter(leg) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13, text="\r")


def palette(leg, text: str, settle: float = 1.5, per_key: float = 0.0) -> None:
    key(leg, "k", 75, modifiers=2)
    leg.wait_for("!!document.querySelector('[role=dialog] [cmdk-input]')", 10, "the palette")
    if per_key:
        for letter in text:
            leg.cdp("Input.insertText", text=letter)
            leg.hold(per_key)
    else:
        leg.cdp("Input.insertText", text=text)
    leg.hold(settle)


def close_palette(leg) -> None:
    for _ in range(3):
        if not leg.eval("!!document.querySelector('[role=dialog] [cmdk-input]')"):
            return
        key(leg, "Escape", 27)
        time.sleep(0.5)


def send(leg, text: str) -> str:
    known = set(leg.eval(SESSIONS))
    leg.goto("/")
    time.sleep(1.5)
    leg.click(selector='[data-slot="composer-rich-input"]')
    leg.cdp("Input.insertText", text=text)
    enter(leg)
    leg.wait_for(f"{SESSIONS}.then(ids => ids.some(id => !{json.dumps(sorted(known))}.includes(id)))", 60, "the chat")
    chat = next(sid for sid in leg.eval(SESSIONS) if sid not in known)
    leg.wait_for(f"{MESSAGES % json.dumps(chat)}.then(m => m.some(([r, t]) => r === 'assistant' && t))", 60, "its reply")
    return chat


def on_screen(leg, text: str) -> bool:
    """Whether the message with *text* is what a click at its own place would hit."""
    return leg.eval(f"""[...document.querySelectorAll('[data-role="user"], [data-slot*="user-message"]')].some(e => {{
        const r = e.getBoundingClientRect(); if (!r.width || !e.innerText.includes({json.dumps(text)})) return false;
        const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
        return !!hit && (e.contains(hit) || hit.contains(e)) }})""")


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()
    tok = f"r{int(time.time())}"
    chat = send(leg, f"Quarterly budget {tok}")
    leg.dismiss_first_run()

    palette(leg, NO_MATCH)
    leg.record("no_match_rows", leg.eval(ROWS))
    leg.record("no_match_marked", leg.eval(MARKED))
    leg.shot("palette-no-match")
    close_palette(leg)

    palette(leg, "theme")
    rows = leg.eval(ROWS)
    leg.record("match_marked_is_first", leg.eval(MARKED) == rows[0])
    leg.record("match_last_row", rows[-1])
    leg.eval("(() => { const l = document.querySelector('[role=dialog] [cmdk-list]'); l.scrollTop = l.scrollHeight })()")
    leg.shot("palette-match")
    close_palette(leg)

    # A fast typist: the chat's title and Enter with no pause must open that chat, never send.
    opened = 0
    before = len(leg.eval(SESSIONS))
    for _ in range(10):
        leg.goto("/")
        time.sleep(0.6)
        palette(leg, f"Quarterly budget {tok}", settle=0)
        enter(leg)
        time.sleep(1.2)
        if leg.eval("!!document.querySelector('[role=dialog] [cmdk-input]')"):
            enter(leg)
            time.sleep(1.2)
        opened += leg.eval(FOCUSED) == chat
        close_palette(leg)
    leg.record("fast_enter_opened_chat", f"{opened}/10")
    leg.record("fast_enter_new_chats", len(leg.eval(SESSIONS)) - before)

    leg.goto("/settings")
    time.sleep(1)
    palette(leg, NO_MATCH)
    leg.record("settings_palette_marked", leg.eval(MARKED))
    leg.shot("settings-palette-no-match")
    close_palette(leg)

    leg.goto("/settings?tab=config:appearance")
    leg.wait_for("!!document.querySelector('[data-slot=\"settings-page-search\"] input')", 20, "the page search")
    for name, text in (("no-match", NO_MATCH), ("match", "font")):
        leg.eval("document.querySelector('[data-slot=\"settings-page-search\"] input').select()")
        leg.cdp("Input.insertText", text=text)
        time.sleep(1)
        leg.record(f"settings_page_ask_{name}", leg.eval(
            "[...document.querySelectorAll('button')].map(b => b.innerText.trim()).find(t => t.startsWith('Ask Hermes:')) ?? ''"))
        leg.shot(f"settings-page-{name}")

    # The whole flow, from an open chat with words waiting in its box.
    leg.goto(f"/{chat}")
    leg.wait_for(f"{FOCUSED}.then(id => id === {json.dumps(chat)})", 20, "the budget chat")
    time.sleep(1.5)
    leg.click(selector='[data-slot="composer-rich-input"]')
    leg.cdp("Input.insertText", text="Unsent draft: compare with last year")
    time.sleep(1)
    question = "where do I turn off the read-aloud voice"
    if question in leg.eval("document.body.innerText"):
        question += f" {tok}"  # an earlier shoot's chat has that title, and a match goes first
    known = set(leg.eval(SESSIONS))
    leg.start_video(leg.out_dir / f"{leg.name}-flow")
    leg.hold(1)
    palette(leg, question, settle=1.2, per_key=0.06)
    enter(leg)
    leg.hold(6)
    leg.stop_video()
    leg.shot("after-enter")
    new = [sid for sid in leg.eval(SESSIONS) if sid not in known]
    leg.record("asked_new_chats", len(new))
    leg.record("asked_from_chat_visible", on_screen(leg, question))
    if new:
        messages = leg.eval(MESSAGES % json.dumps(new[0]))
        leg.record("asked_messages", messages)
        leg.record("asked_focused", leg.eval(FOCUSED) == new[0])
        leg.record("asked_reply", any(role == "assistant" and text for role, text in messages))
    close_palette(leg)
    leg.record("open_chat_user_messages", sum(role == "user" for role, _ in leg.eval(MESSAGES % json.dumps(chat))))
    leg.goto("/")
    leg.eval(f"(async () => (await import('/src/store/session-states.ts')).focusOpenSession({json.dumps(chat)}))()")
    leg.goto(f"/{chat}")
    time.sleep(1.5)
    leg.record("draft_kept", leg.eval(f"({COMPOSER})?.innerText.trim() ?? ''"))
    if leg.name != "head":
        return

    # Text that looks like a command is a question here. Asked from Settings, over a staged reconnect.
    known = set(leg.eval(SESSIONS))
    leg.goto("/settings")
    state = "(async () => { (await import('/src/store/session.ts')).setGatewayState(%s) })()"
    leg.eval(state % "'connecting'")
    palette(leg, "/new voice please", settle=8)
    leg.record("connecting_marked", leg.eval(MARKED))
    enter(leg)
    time.sleep(1)
    leg.record("connecting_new_chats", len([sid for sid in leg.eval(SESSIONS) if sid not in known]))
    leg.shot("connecting-notice")
    leg.eval(state % "'open'")
    leg.wait_for(f"{SESSIONS}.then(ids => ids.some(id => !{json.dumps(sorted(known))}.includes(id)))", 30, "the asked chat")
    new = next(sid for sid in leg.eval(SESSIONS) if sid not in known)
    leg.wait_for(f"{MESSAGES % json.dumps(new)}.then(m => m.some(([r, t]) => r === 'assistant' && t))", 60, "its reply")
    leg.record("slash_messages", leg.eval(MESSAGES % json.dumps(new)))
    time.sleep(1)
    leg.record("asked_from_settings_visible", on_screen(leg, "/new voice please"))
    leg.shot("asked-from-settings")

    leg.goto("/artifacts")
    time.sleep(1.5)
    palette(leg, "where did my files go")
    enter(leg)
    time.sleep(5)
    leg.record("asked_from_library_visible", on_screen(leg, "where did my files go"))
    leg.shot("asked-from-library")
