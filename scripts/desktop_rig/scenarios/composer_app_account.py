"""Composer ``@app:`` account mention: the starter row, the account rows, and a refused stale pick.

Types ``@`` in a new chat and records whether the ``@app:`` starter is offered, then types ``@app:``
and records the account rows (``@app:<app>/<account>``) the agent's scoped account directory lists.
Needs a leg signed in to an independently authorized test account with two accounts on one app
(``APP_ACCOUNT_LEGS=<label>``); other legs only record the starter and an empty account list:

    env APP_ACCOUNT_LEGS=head just desktop-rig shoot scripts/desktop_rig/scenarios/composer_app_account.py \\
        --expect "head.app_starter=True"

On a signed-in leg, pick the first row, reconnect that account from Settings -> Connections in
another window, then press Enter: the turn must be refused with "pick it again" (``stale_pick_refused``).
"""

import os
import time

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
ROWS = "[...document.querySelectorAll('[role=option], [cmdk-item]')].map(e => e.innerText.trim()).filter(Boolean)"


def _type(leg, text):
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text=text)
    time.sleep(1.5)


def _key(leg, key, code, vk, text=None):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk,
                **({"text": text} if text and kind == "keyDown" else {}))
    time.sleep(0.3)


def run(leg):
    _key(leg, "Escape", "Escape", 27)
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 30, "the composer")

    _type(leg, "@")
    rows = leg.eval(ROWS) or []
    leg.record("app_starter", any(r.startswith("@app:") for r in rows))
    leg.shot("at-starters")

    _type(leg, "@app:")
    accounts = [r for r in (leg.eval(ROWS) or []) if "/" in r]
    leg.record("account_rows", "|".join(accounts))
    leg.shot("app-account-rows")

    if leg.name not in os.environ.get("APP_ACCOUNT_LEGS", "").split(",") or len(accounts) < 2:
        return
    _key(leg, "Enter", "Enter", 13, "\r")  # take the first account row
    leg.cdp("Input.insertText", text=" list my recent files")
    leg.shot("picked-account")
    input("Reconnect the picked account in Settings -> Connections, then press Enter here... ")
    _key(leg, "Enter", "Enter", 13, "\r")
    time.sleep(5)
    text = leg.eval("document.body.innerText")
    leg.record("stale_pick_refused", "pick it again" in text)
    leg.shot("stale-pick-refused")
