"""Connections > a connected hosted app: the availability switch's wording, and on the head leg that
turning it off writes only this agent's list (the account-wide Portal policy is untouched).

Needs a real Nous sign-in in each leg home with the app (APP) connected on that account. Never flip
the switch on a leg whose switch writes the account-wide policy (main): pass TOGGLE_LEGS=connhead in the environment.

    just desktop-rig shoot scripts/desktop_rig/scenarios/connector_agent_switch.py \\
        --expect "connhead.switch_title=Available to this agent"
"""

import os
import time

APP = os.environ.get("CONNECTOR_APP", "Linear")
TOGGLE_LEGS = set(filter(None, os.environ.get("TOGGLE_LEGS", "").split(",")))

SHEET_TITLE = """(() => { const h = [...document.querySelectorAll('.conn-card-availability h3')]
  .find(e => e.getBoundingClientRect().width > 0); return h ? h.innerText.trim() : null })()"""
SHEET_BODY = """(() => { const c = [...document.querySelectorAll('.conn-card-availability')]
  .find(e => e.getBoundingClientRect().width > 0); return c ? c.querySelector('p')?.innerText.trim() : null })()"""
SWITCH_STATE = """(() => { const s = [...document.querySelectorAll('.conn-card-availability [role="switch"]')]
  .find(e => e.getBoundingClientRect().width > 0); return s ? s.getAttribute('aria-checked') : null })()"""


def run(leg):
    leg.goto("/connections")
    leg.dismiss_first_run()
    leg.wait_text(APP, 90)
    time.sleep(2)
    leg.shot("connections-page")
    # The app's card in "Connected": its Manage button opens the connection sheet.
    # The app's own card: the smallest ancestor of a Manage button that holds only that one button.
    leg.eval(f"""(() => {{ const cards = [...document.querySelectorAll('button')].filter(e => e.innerText.trim() === 'Manage')
      .map(b => {{ let n = b.parentElement; while (n.parentElement && [...n.parentElement.querySelectorAll('button')]
        .filter(e => e.innerText.trim() === 'Manage').length === 1) n = n.parentElement; return [b, n] }});
      const hit = cards.find(([, n]) => n.innerText.split('\\n').some(t => t.trim() === '{APP}'));
      hit[0].click() }})()""")
    leg.wait_for(f"[...document.querySelectorAll('h2')].some(h => h.innerText.trim() === '{APP}')", 30, "app sheet")
    leg.wait_for(f"{SHEET_TITLE} !== null", 60, "availability card")
    time.sleep(1)
    leg.record("switch_title", leg.eval(SHEET_TITLE))
    leg.record("switch_body", leg.eval(SHEET_BODY))
    leg.record("switch_before", leg.eval(SWITCH_STATE))
    leg.shot("app-sheet")
    if leg.name not in TOGGLE_LEGS:
        return
    if leg.eval(SWITCH_STATE) != "true":
        # Off-then-on below would leave an app that started off turned on for this agent.
        raise RuntimeError(f"[{leg.name}] {APP} starts off for this agent; turn it on before toggling")
    leg.eval("""[...document.querySelectorAll('.conn-card-availability [role="switch"]')]
      .find(e => e.getBoundingClientRect().width > 0).click()""")
    leg.wait_for(f"{SWITCH_STATE} === 'false'", 60, "switch off")
    time.sleep(2)
    leg.record("switch_after_off", leg.eval(SWITCH_STATE))
    leg.shot("app-sheet-off-for-this-agent")
    leg.eval("""[...document.querySelectorAll('.conn-card-availability [role="switch"]')]
      .find(e => e.getBoundingClientRect().width > 0).click()""")
    leg.wait_for(f"{SWITCH_STATE} === 'true'", 60, "switch back on")
    leg.record("switch_after_on", leg.eval(SWITCH_STATE))
