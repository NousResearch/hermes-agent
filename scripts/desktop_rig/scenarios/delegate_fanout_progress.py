"""A delegate_task fan-out in a chat: the card's rows and its done / running / waiting line, mid-run and settled.

The rig's fake model answers a ``RIGFANOUT <n>`` turn with one ``delegate_task`` call of ``n`` tasks and makes each
child take ``RIG_CHILD_SECONDS`` (fake_provider.py). ``FANOUT_TASKS`` (default 9) sets ``n``. Legs named in
``WAVE_LEGS`` (comma list) first get ``delegation: {max_concurrent_children: 2, max_tasks_per_call: n}`` in their
home config, so their fan-out runs two at a time; other legs keep the seeded defaults:

    WAVE_LEGS=head just desktop-rig shoot scripts/desktop_rig/scenarios/delegate_fanout_progress.py \\
        --expect "head.peak_running=2" --expect "head.progress_end=9 of 9 done"
"""

import os
import time

CARD = "[data-delegate-card]"
PROGRESS = '[data-slot="delegate-progress"]'
EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
# Last card in the chat: this run's fan-out, never one an earlier shoot left on the landing chat.
STATE = f"""(() => {{
  const cards = [...document.querySelectorAll('{CARD}')]; const card = cards[cards.length - 1];
  if (!card) return null;
  const line = card.querySelector('{PROGRESS}');
  const labels = [...card.querySelectorAll('[aria-label]')].map(e => e.getAttribute('aria-label'));
  return {{ progress: line ? line.innerText : null, rows: card.querySelectorAll('[data-conversation-scaffold] button').length,
            running: labels.filter(l => /running/i.test(l)).length }};
}})()"""


def _configure(leg, tasks: int) -> None:
    if leg.name not in {n.strip() for n in os.environ.get("WAVE_LEGS", "").split(",") if n.strip()}:
        return
    path = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "config.yaml"
    text = path.read_text(encoding="utf-8")
    if "\ndelegation:" not in f"\n{text}":  # the seed writes no delegation section; a re-shoot keeps the first
        path.write_text(f"{text.rstrip()}\ndelegation:\n  max_concurrent_children: 2\n  max_tasks_per_call: {tasks}\n",
                        encoding="utf-8")


def _send(leg, text: str) -> None:
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.5)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13,
                **({"text": "\r"} if kind == "keyDown" else {}))


def run(leg):
    tasks = int(os.environ.get("FANOUT_TASKS", "9"))
    _configure(leg, tasks)
    leg.assert_redesign_shell(timeout=120)
    _send(leg, f"RIGFANOUT {tasks} r{int(time.time())} summarize every section of the report")
    leg.wait_for(f"!!document.querySelector('{CARD}')", 90, "the delegate card")

    peak, mid_shot, last = 0, False, None
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        state = leg.eval(STATE) or {}
        last = state
        peak = max(peak, state.get("running", 0))
        if not mid_shot and state.get("running", 0) > 0 and "done" in (state.get("progress") or "") \
                and not (state.get("progress") or "").startswith("0 "):
            leg.record("progress_mid", state.get("progress"))
            leg.shot("fanout-mid-run")
            mid_shot = True
        if state.get("rows", 0) >= tasks and state.get("running", 0) == 0 and (
                state.get("progress") is None or state["progress"].startswith(f"{tasks} of {tasks}")):
            if mid_shot or state.get("progress") is None:
                break
        time.sleep(0.4)
    if not mid_shot:  # a leg with no progress line: shoot its card while children run anyway
        leg.shot("fanout-mid-run")
    leg.record("peak_running", peak)
    leg.record("rows", (last or {}).get("rows"))
    leg.record("progress_end", (last or {}).get("progress"))
    leg.eval(f"document.querySelectorAll('{CARD}')[document.querySelectorAll('{CARD}').length - 1]"
             ".scrollIntoView({block: 'center'})")
    time.sleep(1.0)
    leg.shot("fanout-settled")
