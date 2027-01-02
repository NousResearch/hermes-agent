"""Composer ghost-completion from the prompt history the classic CLI and the TUI share.

Seeds the leg's ``.hermes_history`` as the CLI writes it, types the start of a seeded prompt in a
new chat, records the dim ghost text, takes it with Right arrow, sends a new prompt and checks the
CLI's file now holds it, then shows that prompt completing in another new chat:

    just desktop-rig shoot scripts/desktop_rig/scenarios/composer_history_suggest.py \\
        --expect "head.ghost=e open pull requests for hermes desktop" --expect "head.sent_in_cli_file=True"
"""

import json
import time

from prompt_toolkit.history import FileHistory

SEEDED = "summarize the open pull requests for hermes desktop"
SENT = "write release notes for the composer change"
EDITOR = '[data-slot="composer-rich-input"]'
GHOST = '[data-slot="composer-history-ghost"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"


def _history(leg):
    return FileHistory(str(leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / ".hermes_history"))


def _key(leg, key, code, vk, text=None):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk,
                **({"text": text} if text and kind == "keyDown" else {}))
    time.sleep(0.3)


def _new_chat_and_type(leg, text):
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()  # a fresh home's welcome cards can land after the reload
    try:
        leg.wait_for(f"!!{VISIBLE}", 30, "the composer")
    except TimeoutError:
        leg.shot("no-composer")
        leg.record("page_text", leg.eval("document.body.innerText.slice(0, 1500)"))
        raise
    leg.eval(f"{VISIBLE}.focus()")
    # A draft an earlier run left in the new-chat composer is not part of this one.
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text=text)
    time.sleep(1.0)


def _ghost(leg):
    return leg.eval(f"""(() => {{ const g = [...document.querySelectorAll('{GHOST}')]
        .find(e => e.getBoundingClientRect().width > 0); return g ? g.lastElementChild.innerText : null }})()""")


def _aligned(leg):
    """The ghost starts exactly where the draft's text ends (same line, same x), not re-wrapped."""
    return leg.eval(f"""(() => {{ const ed = {VISIBLE}; const g = document.querySelector('{GHOST}');
        if (!ed || !g) return null; const r = document.createRange(); r.selectNodeContents(ed);
        const end = [...r.getClientRects()].pop(), start = g.lastElementChild.getClientRects()[0];
        return Math.abs(end.right - start.left) < 2 && Math.abs(end.top - start.top) < 2 }})()""")


def run(leg):
    history = _history(leg)
    history.store_string("deploy staging")
    history.store_string(SEEDED)
    # A fresh renderer, so the history is read after the CLI wrote it.
    leg.eval("window.__beforeReload = true; location.reload()")
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            if leg.eval("!window.__beforeReload && document.readyState === 'complete'"):
                break
        except RuntimeError:  # the old page's context went away mid-call
            pass
        time.sleep(0.5)
    leg.assert_redesign_shell(timeout=120)
    leg.dismiss_first_run()

    _new_chat_and_type(leg, "summarize th")
    leg.record("ghost", _ghost(leg))
    leg.record("ghost_aligned", _aligned(leg))
    leg.shot("ghost-from-cli-history")

    _key(leg, "ArrowRight", "ArrowRight", 39)
    leg.record("accepted", leg.eval(f"{VISIBLE}.innerText.trim()"))
    leg.record("ghost_after_accept", _ghost(leg))
    leg.shot("ghost-accepted")

    leg.eval(f"{VISIBLE}.replaceChildren()")
    leg.cdp("Input.insertText", text=SENT)
    time.sleep(0.5)
    _key(leg, "Enter", "Enter", 13, "\r")
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and next(iter(_history(leg).load_history_strings()), None) != SENT:
        time.sleep(0.5)
    leg.record("sent_in_cli_file", next(iter(_history(leg).load_history_strings()), None) == SENT)

    _new_chat_and_type(leg, "write rel")
    leg.record("ghost_from_desktop_send", _ghost(leg))
    leg.record("ghost_from_desktop_send_aligned", _aligned(leg))
    leg.shot("ghost-from-desktop-send")
    leg.record("file_entries", json.dumps(list(_history(leg).load_history_strings())[:3]))
