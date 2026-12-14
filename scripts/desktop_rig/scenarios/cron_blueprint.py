"""Routines > New routine > Template: the blueprint catalog, then one blueprint's form.

Records every template title the sheet lists and whether BLUEPRINT is among them; on a leg that
lists it, picks it and records the sheet's text:

    BLUEPRINT="Meeting prep packs" just desktop-rig shoot scripts/desktop_rig/scenarios/cron_blueprint.py \\
        --expect "head.listed=True" --expect "main.listed=False"
"""

import json
import os
import time

BLUEPRINT = os.environ.get("BLUEPRINT", "Meeting prep packs")
TITLES = """[...document.querySelectorAll('.routines-template-title')].map(e => e.textContent.trim())"""
SHEET_TEXT = """(document.querySelector('[role=dialog]') || document.body).innerText"""


def run(leg):
    # A previous shoot can leave the routine sheet open over the page.
    leg.eval("document.querySelector('[role=dialog] button[aria-label=Close]')?.click()")
    time.sleep(1.0)
    leg.goto("/cron")
    leg.dismiss_first_run()
    leg.goto("/cron")
    leg.click("New routine", timeout=60)
    # "Start from" is a radio group whose options are labels ("Template / Pick from templates").
    leg.wait_for("""[...document.querySelectorAll('[role=dialog] label')]
      .some(e => e.innerText.trim().startsWith('Template'))""", 30, "Start from options")
    leg.eval("""[...document.querySelectorAll('[role=dialog] label')]
      .find(e => e.innerText.trim().startsWith('Template')).click()""")
    leg.wait_for(f"{TITLES}.length > 0", 60, "template rows")
    titles = leg.eval(TITLES)
    leg.record("titles", titles)
    listed = BLUEPRINT in titles
    leg.record("listed", listed)
    leg.shot("templates")
    if not listed:
        return
    leg.eval(f"""(() => {{ const e = [...document.querySelectorAll('.routines-template')]
      .find(e => e.querySelector('.routines-template-title')?.textContent.trim() === {json.dumps(BLUEPRINT)});
      e?.scrollIntoView({{block: 'center'}}); e?.click() }})()""")
    leg.wait_for(f"{TITLES}.length === 0", 30, "template form")
    time.sleep(1.0)
    leg.record("form_text", leg.eval(SHEET_TEXT))
    leg.shot("template-form")
