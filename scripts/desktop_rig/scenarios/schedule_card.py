"""The "Schedule these jobs?" card: one turn's proposals on one card, kept in part, and a denied card.

Chat 1: the fake model proposes two jobs in one turn (``rig-tool-call:`` through the ``tool_call`` bridge,
scripts/desktop_rig/fake_provider.py). One card lists both at the turn's end; job 1 is unticked and the
card allowed, so only job 2 is saved. Chat 2 proposes one job and the card is denied: nothing is saved.
Each step is shot, and the saved jobs are read back from the leg's own backend:

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/schedule_card.py \\
        --expect "head.cards_in_turn=1" --expect "head.kept=['Water plants']" --expect "head.denied_saved=[]"
"""

import json
import time

CARD = '[data-slot="tool-approval-card"]'
EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE_EDITOR = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
JOBS = """(async () => { const api = await import('/src/hermes.ts');
  return (await api.getCronJobs('all')).filter(j => (j.name || '').includes(%s)).map(j => j.name).sort() })()"""


def _job(name: str, when: str, token: str) -> dict:
    return {"name": "cronjob_manage", "arguments": {
        "action": "create", "name": f"{name} {token}", "schedule": when,
        "prompt": f"Remind the user: {name.lower()}."}}


def _propose(leg, token: str, jobs: list[dict]) -> None:
    """Send one message whose reply bridges every job through one ``tool_call``."""
    bridge = {"name": "tool_call", "arguments": {"calls": jobs}}
    leg.goto("/")
    leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE_EDITOR}", 90, "the composer")
    leg.eval(f"{VISIBLE_EDITOR}.focus()")
    leg.cdp("Input.insertText", text=f"Plan for {token}. rig-tool-call: {json.dumps(bridge)}")
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)
    leg.wait_for(f"!!document.querySelector('{CARD} [data-slot=\"tool-approval-actions\"]')", 120, "the job card")
    time.sleep(1.5)


def _cards(leg) -> int:
    return leg.eval(f"[...document.querySelectorAll('{CARD}')].filter(e => e.getBoundingClientRect().width > 0).length")


def _press(leg, label: str) -> None:
    """Press the card button whose first word is *label* (\"Allow ↵\" carries its shortcut)."""
    leg.eval(f"""(() => {{ const b = [...document.querySelectorAll('{CARD} button')]
      .find(e => e.innerText.trim().startsWith({json.dumps(label)}) && e.getBoundingClientRect().width > 0);
      b.setAttribute('data-rig-press', ''); return true }})()""")
    leg.click(selector="[data-rig-press]")
    leg.eval("document.querySelector('[data-rig-press]')?.removeAttribute('data-rig-press')")


def _settled(leg, token: str, expect: int) -> list[str]:
    for _ in range(40):
        names = leg.eval(JOBS % json.dumps(token))
        if len(names) >= expect and not _cards(leg):
            return names
        time.sleep(1)
    return leg.eval(JOBS % json.dumps(token))


def run(leg) -> None:
    token = f"r{int(time.time())}"
    _propose(leg, token, [_job("Pay rent", "in 3h", token), _job("Water plants", "every day at 8am", token)])
    leg.record("cards_in_turn", _cards(leg))
    leg.record("rows", leg.eval(f"[...document.querySelectorAll('{CARD} [data-slot=\"tool-approval-jobs\"] label')]"
                                ".map(e => e.innerText.trim())"))
    leg.shot("1-card-both-ticked")
    leg.click(selector=f'{CARD} [data-job-index="1"]')
    time.sleep(0.8)
    leg.record("count_line", leg.eval(f"document.querySelector('{CARD} [data-slot=\"tool-approval-jobs-count\"]')"
                                      "?.innerText.trim()"))
    leg.shot("2-job-1-unticked")
    _press(leg, "Allow")
    kept = _settled(leg, token, 1)
    leg.record("kept", [n.replace(f" {token}", "") for n in kept])
    time.sleep(2)
    leg.shot("3-allowed-one-saved")

    deny_token = f"d{int(time.time())}"
    _propose(leg, deny_token, [_job("Renew passport", "in 2h", deny_token)])
    leg.shot("4-single-card")
    leg.click(selector=f"{CARD} [data-approval-deny]")
    leg.record("denied_saved", _settled(leg, deny_token, 0))
    time.sleep(2)
    leg.shot("5-denied-nothing-saved")
    leg.goto("/cron")  # what was saved: the kept job only
    leg.wait_text(f"Water plants {token}", 60)
    time.sleep(2)
    names = [f"Pay rent {token}", f"Water plants {token}", f"Renew passport {deny_token}"]
    listed = leg.eval(f"(() => {{ const t = document.body.innerText; return {json.dumps(names)}.filter(n => t.includes(n)) }})()")
    leg.record("routines_listed", sorted(n.rsplit(" ", 1)[0] for n in listed))
    leg.shot("6-routines-show-kept-job")
