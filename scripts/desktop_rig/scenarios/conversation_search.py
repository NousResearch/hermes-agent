"""Find an old message of a long stored chat with Cmd/Ctrl+F and jump to it.

Seed the chat first: a few hundred rows (a compression lineage works too) whose RIG_NEEDLE message
sits far before the loaded transcript window, titled RIG_CHAT. The scenario opens the chat, types the
needle into the find bar, then (when the build has it) hands the query to the stored-transcript search,
picks the first hit and waits for the transcript to scroll to the outlined match:

    just desktop-rig shoot scripts/desktop_rig/scenarios/conversation_search.py \\
        --expect "head.needle_rendered_before=False" --expect "head.match_outlined=True"
"""

import json
import os
import time

CHAT = os.environ.get("RIG_CHAT", "Launch planning")
NEEDLE = os.environ.get("RIG_NEEDLE", "zebrafinch")
NEWEST = os.environ.get("RIG_NEWEST", "Answer 299")
SEARCH_LABEL = "Search in chat"

ROW = """(() => [...document.querySelectorAll('[data-slot="row-button"], a, button')]
  .find(e => e.getBoundingClientRect().width > 0 && e.innerText.includes(%s)) || null)()"""


def pause(leg, seconds):
    leg.eval(f"new Promise(r => setTimeout(r, {int(seconds * 1000)}))")


def key(leg, name, code, vk, modifiers=0):
    for kind in ("rawKeyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=name, code=code, windowsVirtualKeyCode=vk, modifiers=modifiers)


def needle_rendered(leg):
    return leg.eval(f"""[...document.querySelectorAll('[data-message-id]')]
        .some(e => e.innerText.includes({json.dumps(NEEDLE)}))""")


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()
    leg.wait_for(f"!!{ROW % json.dumps(CHAT)}", 60, f"the {CHAT!r} chat row")
    leg.eval(f"{ROW % json.dumps(CHAT)}.click()")
    leg.wait_text(NEWEST, 60)
    pause(leg, 3)
    leg.record("needle_rendered_before", needle_rendered(leg))
    leg.record("loaded_rows", leg.eval("document.querySelectorAll('[data-message-id]').length"))
    leg.click(selector='[data-slot="composer-bounds"]')
    key(leg, "f", "KeyF", 70, modifiers=2)  # Ctrl+F: the find bar
    leg.wait_for("!!document.activeElement && document.activeElement.tagName === 'INPUT'", 20, "the find bar input")
    leg.cdp("Input.insertText", text=NEEDLE)
    pause(leg, 2)
    leg.record("find_bar_count", leg.eval("document.activeElement.parentElement?.innerText.trim() || ''"))
    full = f'button[aria-label="{SEARCH_LABEL}"]'
    has_full = leg.eval(f"""[...document.querySelectorAll({json.dumps(full)})]
        .some(e => e.getBoundingClientRect().width > 0 && !e.closest('[data-chat-surface] header'))""")
    leg.record("find_bar_offers_full_search", bool(has_full))
    leg.shot("1-find-bar")
    if not has_full:
        leg.record("match_outlined", False)
        return
    leg.eval(f"""[...document.querySelectorAll({json.dumps(full)})]
        .find(e => e.getBoundingClientRect().width > 0 && !e.closest('[data-chat-surface] header')).click()""")
    hit = f"""[...document.querySelectorAll('[role="dialog"] button')]
        .find(e => e.innerText.includes({json.dumps(NEEDLE)}))"""
    leg.wait_for(f"!!({hit})", 30, "a stored-transcript hit")
    leg.record("popover_text", leg.dom_text('[role="dialog"]'))
    leg.shot("2-search-results")
    leg.eval(f"({hit}).click()")
    matched = f"""(() => {{ const e = document.querySelector('[data-conversation-match]');
        return !!e && e.innerText.includes({json.dumps(NEEDLE)}) }})()"""
    leg.wait_for(matched, 30, "the outlined match")
    time.sleep(1.5)
    leg.record("match_outlined", True)
    leg.record("match_in_view", leg.eval("""(() => { const r = document.querySelector('[data-conversation-match]')
        .getBoundingClientRect(); return r.top >= 0 && r.bottom <= innerHeight })()"""))
    leg.record("match_outline", leg.eval("""(() => { const e = document.querySelector('[data-conversation-match]');
        const b = e.querySelector('.composer-human-message') || e; return getComputedStyle(b).outlineStyle })()"""))
    leg.shot("3-jumped-to-match")
