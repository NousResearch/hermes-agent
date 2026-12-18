"""Run a shell code fence from a chat reply in a new terminal tab.

The rig's fake model answers a ``[[reply]]`` prompt with a bash fence whose middle line reads from
the terminal. Head shows Run beside Copy, confirms with the exact script, opens a new terminal tab
and pastes the script as one entry: ``read`` waits for the person instead of eating the next line
as its answer. Main has Copy only.

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/chat_fence_run_terminal.py \\
        --expect "head.run_button=True" --expect "main.run_button=False" \\
        --expect "head.read_waited=True" --expect "head.answered=True"

The fence's hover controls are opacity 0 until hover and the rig Electron has no mouse, so the
scenario adds a style that shows them for the shots (the click works either way).
"""

import time

SCRIPT = 'echo "rig line one"\\nread -r -p "name? " who; echo "hi [$who]"\\necho "rig line three"'
PROMPT = "show me a script [[reply]]Run this:\\n\\n```bash\\n" + SCRIPT + "\\n```\\n"
COMPOSER = """(() => {
  const el = [...document.querySelectorAll('[data-slot="composer-rich-input"], textarea, [contenteditable="true"]')]
    .find(e => e.getBoundingClientRect().width > 200)
  if (!el) return false
  el.focus()
  return true
})()"""
FENCE = "[...document.querySelectorAll('[data-slot=\"code-card\"]')].find(e => e.innerText.includes('rig line three'))"
RUN = f"{FENCE}?.querySelector('button[aria-label=\"Run in terminal\"]')"
SHOW_HOVER = """(() => {
  const s = document.createElement('style')
  s.textContent = '[data-slot="code-card"] > div.absolute { opacity: 1 !important }'
  document.head.append(s)
  return true
})()"""
TERMINAL_TEXT = """(async () => {
  const { readActiveTerminal } = await import('/src/app/right-sidebar/terminal/buffer.ts')
  const r = readActiveTerminal({ start: 0, count: 400 })
  return r ? r.text : null
})()"""


def _key(leg, key, code, vk, text=None):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk,
                **({"text": text} if text and kind == "keyDown" else {}))


def _terminal(leg) -> str:
    return leg.eval(TERMINAL_TEXT) or ""


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    leg.wait_for(COMPOSER, 60, "the composer")
    leg.cdp("Input.insertText", text=PROMPT)
    _key(leg, "Enter", "Enter", 13, "\r")
    leg.wait_for(f"!!{FENCE}", 90, "the reply's bash fence")
    leg.eval(SHOW_HOVER)
    time.sleep(1.0)
    has_run = bool(leg.eval(f"!!{RUN}"))
    leg.record("run_button", has_run)
    leg.eval(f"{FENCE}.scrollIntoView({{block: 'center'}})")
    leg.shot("fence")
    if not has_run:
        return

    leg.click(selector='[data-slot="code-card"] button[aria-label="Run in terminal"]')
    leg.wait_for("!!document.querySelector('[role=dialog]')", 20, "the confirm dialog")
    leg.record("dialog_shows_script", leg.eval(
        "document.querySelector('[role=dialog]').innerText.includes('read -r -p')"))
    leg.shot("confirm")
    leg.click("Run")

    # The script's first line runs, then `read` holds the rest: line three must not have run yet.
    deadline = time.time() + 60
    text = ""
    while time.time() < deadline:
        text = _terminal(leg)
        if "name? " in text:
            break
        time.sleep(0.5)
    time.sleep(1.5)
    text = _terminal(leg)
    leg.record("first_line_ran", "\nrig line one" in text)
    leg.record("read_waited", "name? " in text and "\nrig line three" not in text and "\nhi [" not in text)
    leg.shot("terminal-waiting")

    leg.cdp("Input.insertText", text="teknium")
    _key(leg, "Enter", "Enter", 13, "\r")
    deadline = time.time() + 20
    while time.time() < deadline and "\nrig line three" not in text:
        time.sleep(0.5)
        text = _terminal(leg)
    leg.record("answered", "hi [teknium]" in text and "\nrig line three" in text)
    leg.record("terminal_tail", text.strip()[-400:])
    leg.shot("terminal-done")
