"""Find bar over a focused terminal: Ctrl/Cmd+F searches the terminal's scrollback.

Opens the terminal pane, prints a few lines containing the query, presses the find chord with
the terminal focused, types the query, records the bar's counter, then steps to the next match
with Enter and records it again. Shoot it on a fresh `up`: it opens the terminal pane, and a
second run on the same app can find that pane collapsed.

    just desktop-rig shoot scripts/desktop_rig/scenarios/terminal_find.py \\
        --expect "head.counter=3/3" --expect "head.counter_after_next=1/3" --expect "main.counter=0/0"
"""

import time

QUERY = "needle"
# The typed command never spells the query, so exactly its three output rows match.
COMMAND = 'w=nee; printf "alpha ${w}dle\\nbeta\\ngamma ${w}dle\\n${w}dle delta\\n"'
TERMINAL = "[data-interactive-terminal]"
VISIBLE_TERMINAL = f"[...document.querySelectorAll('{TERMINAL}')].find(e => e.getBoundingClientRect().width > 0)"
COUNTER = '[data-slot="find-bar"] [aria-live]'


def _key(leg, key, code, vk, modifiers=0, text=None):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk,
                modifiers=modifiers, **({"text": text} if text and kind == "keyDown" else {}))
    time.sleep(0.3)


def run(leg):
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    leg.assert_redesign_shell(timeout=120)
    _key(leg, "Escape", "Escape", 27)

    leg.eval("""(async () => { const m = await import('/src/app/right-sidebar/terminal/reveal-focus.ts');
        if (!document.querySelector('[data-interactive-terminal]')) m.toggleTerminalPane() })()""")
    leg.wait_for(f"!!{VISIBLE_TERMINAL}?.querySelector('.xterm-helper-textarea')", 60, "an interactive terminal")
    time.sleep(3.0)  # the shell prints its prompt

    leg.click(selector=f"{TERMINAL} .xterm-screen")
    leg.wait_for(f"{VISIBLE_TERMINAL}.contains(document.activeElement)", 10, "terminal focus")
    leg.cdp("Input.insertText", text="clear")
    _key(leg, "Enter", "Enter", 13, text="\r")
    time.sleep(0.8)
    leg.cdp("Input.insertText", text=COMMAND)
    _key(leg, "Enter", "Enter", 13, text="\r")
    time.sleep(1.5)
    leg.record("focus_in_terminal", leg.eval(f"{VISIBLE_TERMINAL}.contains(document.activeElement)"))

    mod = 4 if leg.eval("navigator.platform.startsWith('Mac')") else 2  # Meta on macOS, else Ctrl
    _key(leg, "f", "KeyF", 70, modifiers=mod)
    leg.wait_for("!!document.querySelector('[data-slot=\"find-bar\"] input')", 10, "the find bar")
    time.sleep(0.5)
    leg.eval("document.querySelector('[data-slot=\"find-bar\"] input').focus()")
    leg.cdp("Input.insertText", text=QUERY)
    time.sleep(1.2)  # 200 ms debounce + the search
    leg.record("counter", leg.dom_text(COUNTER))
    leg.shot("find-typed")

    _key(leg, "Enter", "Enter", 13, text="\r")
    time.sleep(0.8)
    leg.record("counter_after_next", leg.dom_text(COUNTER))
    leg.shot("find-next")

    # Escape closes the bar and hands focus back to the terminal on head.
    _key(leg, "Escape", "Escape", 27)
    time.sleep(0.5)
    leg.record("closed_focus_in_terminal", leg.eval(f"{VISIBLE_TERMINAL}.contains(document.activeElement)"))
