"""A message sent while the agent is working: does the interrupted turn's work stay in the chat?

The fake model answers ``[[tool-loop: <n>]]`` with a slow run of tool calls; ``RIG_BACKGROUND=1``
makes the working turn one a background command's completion woke instead (no prompt row of its
own). Each leg waits for a few calls, sends a second message (``display.busy_input_mode`` defaults
to ``interrupt``), then counts the "Worked for" lines right after the send and once the new turn
settles. Each step writes a line of text, so each keeps a work line of its own. In background mode the
first turn has one too, so ``*_work_kept`` asks for a second. ``RIG_MACHINE=<label>`` runs the chat on a remote machine (``up --machine "<label>=REF"``).

    RIG_MACHINE=Box RIG_BACKGROUND=1 just desktop-rig shoot --run "$RUN" \\
        scripts/desktop_rig/scenarios/interrupt_keeps_work.py \\
        --expect "head.after_work_kept=True" --expect "head.settled_work_kept=True"
"""

import glob
import os
import sqlite3
import time

SUMMARY = "[...document.querySelectorAll('[data-slot=\"aui_turn-work-summary\"]')].filter(e => e.getBoundingClientRect().width > 0)"
STEPS = "((document.querySelector('[data-slot=\"aui_thread-viewport\"], main')?.innerText ?? document.body.innerText).match(/Working on step \\d+/g)?.length ?? 0)"
MOUNTED = "(document.body.textContent.match(/Working on step \\d+/g)?.length ?? 0)"
STATE = f"""(() => {{
  const text = document.body.innerText;
  return {{ steps: {STEPS}, mounted: {MOUNTED}, summaries: {SUMMARY}.map(e => e.innerText.trim()),
           waiting: /Waiting (on|for)/i.test(text) }} }})()"""


def _db_steps(leg, token: str) -> int:
    """Finished tool steps of this run's chat, read from the backend's own state.db (local or machine)."""
    root = leg.out_dir.parent / "legs" / leg.name
    total = 0
    for db in glob.glob(str(root / "**" / ".hermes" / "state.db"), recursive=True):
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
            total += conn.execute(
                """SELECT COUNT(*) FROM messages t WHERE t.role = 'tool' AND t.content LIKE '%step %'
                     AND t.session_id IN (SELECT session_id FROM messages WHERE content LIKE ?)""",
                (f"%{token}%",)).fetchone()[0]
    return total


def _send(leg, text: str) -> None:
    leg.click(selector='[data-slot="composer-rich-input"]', timeout=60)
    leg.cdp("Input.insertText", text=text)
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter", windowsVirtualKeyCode=13)
    leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter", windowsVirtualKeyCode=13)


SHAPE = """(async () => { const st = (await import('/src/store/session-states.ts')).$sessionStates.get();
  const id = (await import('/src/store/session.ts')).$activeSessionId.get(); const s = st[id];
  if (!s) return {id, missing: true};
  return {id, streamId: s.streamId ?? null, turnLive: s.turnLive ?? null, anchor: s.turnAnchorId ?? null, rows: s.messages.slice(-12).map(m => [m.id.slice(-18), m.role,
    m.pending ? 'pending' : '', m.interim ? 'interim' : '', m.hidden ? 'hidden' : '', m.afterHiddenPrompt ? 'AHP' : '', m.id,
    (m.parts ?? []).map(p => p.type === 'text' ? 't:' + String(p.text).slice(0, 18) : p.type === 'tool-call' ? 'call' : p.type).join(',')])} })()"""


def _busy(leg) -> bool:
    return bool(leg.eval("(async () => (await import('/src/store/session.ts')).$busy.get())()"))


def run(leg) -> None:
    token = f"r{int(time.time())}"
    # RIG_MACHINE=<label>: run the chat on a remote machine (``up --machine "<label>=HEAD"``).
    if os.environ.get("RIG_MACHINE"):
        leg.switch_machine(os.environ["RIG_MACHINE"])
    leg.goto("/")
    leg.dismiss_first_run()
    # RIG_BACKGROUND=1: the working turn is one a background command's completion woke, not a prompt.
    loop = "bg-tool-loop" if os.environ.get("RIG_BACKGROUND") else "tool-loop"
    _send(leg, f"work through this slowly {token} [[{loop}: 12]]")

    deadline = time.monotonic() + 120
    while _db_steps(leg, token) < 3:
        if time.monotonic() > deadline:
            raise TimeoutError(f"[{leg.name}] the turn never finished three steps")
        time.sleep(0.2)
    # Land the message inside a model request (the 3 s pause after a step's tool result), the
    # window a real model spends most of a turn in.
    time.sleep(0.8)
    leg.record("shape_before", leg.eval(SHAPE))
    before = leg.eval(STATE)
    leg.record("before", before)
    leg.shot("1-working")

    _send(leg, f"actually, stop and just say hi {token} [[slow: 5]]")
    timeline = []
    for _ in range(16):
        time.sleep(0.25)
        timeline.append(leg.eval(STATE))
    leg.record("timeline", timeline)
    leg.record("shape_after", leg.eval(SHAPE))
    after = timeline[-1]
    leg.record("after_steps", after["steps"])
    # The prompted turn has a line of its own (it started the background command, or worked before
    # the send); the interrupted turn's work must add a second one, not vanish into the first.
    leg.record("after_lines", len(after["summaries"]))
    leg.record("after_work_kept", len(after["summaries"]) >= 2)
    leg.shot("2-just-after-send")

    deadline = time.monotonic() + 60
    while _busy(leg) and time.monotonic() < deadline:
        time.sleep(0.5)
    time.sleep(1.5)
    settled = leg.eval(STATE)
    leg.record("settled_steps", settled["steps"])
    leg.record("settled_lines", len(settled["summaries"]))
    leg.record("settled_work_kept", len(settled["summaries"]) >= 2)
    leg.record("settled_summaries", settled["summaries"])
    leg.shot("3-settled")
