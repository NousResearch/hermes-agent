"""Sidebar search excerpt: emoji and literal markers stay exact, and a click on it opens the chat.

    just desktop-rig up --leg base=origin/main --leg head=$PWD
    just desktop-rig shoot --run <run> scripts/desktop_rig/scenarios/sidebar_search_excerpt_click.py \\
        --expect "head.marks=quokka,quokka" --expect "head.opened=True"

Starts a chat whose message holds two emoji, a per-run word followed by a colon, literal HTML and
literal ``>>>``/``<<<`` markers, renames it so the word is only in the message, opens another
page, searches ``<word>:``, records the excerpt and its bold words, then clicks the bold word and
records whether the chat opened. The window is recorded continuously by ``rig_recorder``.
"""

import importlib.util
import json
import time
from pathlib import Path

_spec = importlib.util.spec_from_file_location("rig_recorder", Path(__file__).with_name("rig_recorder.py"))
_rec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rec)

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

SEARCH_INPUT = """[...document.querySelectorAll('.portal-sidebar input')]
  .find(e => e.getBoundingClientRect().width > 0 && /search/i.test(e.getAttribute('aria-label') || ''))"""

ROW = """(() => { const item = [...document.querySelectorAll('.portal-session-item')]
  .find(e => e.getBoundingClientRect().width > 0 && e.innerText.includes(%s));
  if (!item) return null;
  const ex = item.querySelector('[data-slot="session-search-excerpt"]');
  return { text: item.innerText, excerpt: ex ? ex.textContent : null,
    marks: ex ? [...ex.querySelectorAll('mark')].map(m => m.textContent) : [],
    markup_parsed: !!item.querySelector('b, img, script') } })()"""


def hold(seconds: float) -> None:
    time.sleep(seconds)


def send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def new_chat(leg, text: str) -> str:
    known = {sid for sid, _ in leg.eval(SESSIONS)}
    leg.goto("/")
    time.sleep(1.5)
    send(leg, text)
    leg.wait_for(f"{SESSIONS}.then(r => r.some(([id]) => !{json.dumps(sorted(known))}.includes(id)))", 60, "chat listed")
    chat = next(sid for sid, _ in leg.eval(SESSIONS) if sid not in known)
    leg.wait_for(f"{SESSIONS}.then(r => r.some(([id, n]) => id === {json.dumps(chat)} && n >= 2))", 60, "answered")
    return chat


def search(leg, text: str) -> None:
    if not leg.eval(f"!!{SEARCH_INPUT}"):
        leg.click(selector='.portal-sidebar button[aria-label="Search chats"]')
    leg.wait_for(f"!!{SEARCH_INPUT}", 20, "the search field")
    leg.eval(f"(() => {{ const i = {SEARCH_INPUT}; i.focus(); i.select(); return true }})()")
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Backspace", code="Backspace", windowsVirtualKeyCode=8)
    leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Backspace", code="Backspace", windowsVirtualKeyCode=8)
    leg.cdp("Input.insertText", text=text)



def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    tok = f"{int(time.time()) % 100000}"
    word = f"quokka{tok}"
    chat = new_chat(leg, f"\U0001F680\U0001F680 {word}: literal <b>bold</b> and >>>markers<<< stay text, {word} again.")
    title = f"Weekly sync {tok}"
    leg.eval(f"(async () => (await import('/src/api/sessions.ts')).renameSession({json.dumps(chat)}, {json.dumps(title)}))()")
    leg.goto("/")
    time.sleep(2)

    recorder = _rec.Recorder(leg)
    try:
        hold(1.5)
        search(leg, f"{word}:")
        leg.wait_for(f"!!{ROW % json.dumps(title)}", 30, "the renamed chat as a hit")
        hold(2.5)
        row = leg.eval(ROW % json.dumps(title))
        leg.record("excerpt", row["excerpt"])
        leg.record("marks", ",".join(row["marks"]))
        leg.record("markup_parsed", row["markup_parsed"])
        leg.assert_redesign_shell()
        leg.shot("excerpt")
        target = '.portal-session-item [data-slot="session-search-excerpt"] mark'
        if row["excerpt"] and leg.eval(f"!!document.querySelector({json.dumps(target)})"):
            leg.click(selector=target)
            hold(2.5)
        leg.record("opened", chat in leg.eval("location.hash + location.pathname"))
        leg.shot("after-excerpt-click")
        hold(1.0)
    finally:
        leg.record("video_frames", recorder.stop())
