"""Cron page: the Automation Blueprints list, then one blueprint's create form.

Records every blueprint title the list shows and whether BLUEPRINT is among them; on a leg that
lists it, opens its form and records the field labels:

    BLUEPRINT="Meeting prep packs" just desktop-rig shoot scripts/desktop_rig/scenarios/cron_blueprint.py \\
        --expect "head.listed=True" --expect "main.listed=False"
"""

import json
import os

BLUEPRINT = os.environ.get("BLUEPRINT", "Meeting prep packs")
# Blueprint rows follow the section label the page prints above them.
TITLES = """(() => {
  const label = [...document.querySelectorAll('*')].find(e => e.children.length === 0
    && e.textContent?.trim() === 'Blueprints' && e.getBoundingClientRect().width > 0);
  const titles = [];
  for (let row = label?.nextElementSibling; row; row = row.nextElementSibling) {
    const text = row.textContent.trim();
    if (text) titles.push(text);
  }
  return titles;
})()"""
FORM_LABELS = """[...document.querySelectorAll('[role=dialog] label, [role=dialog] [data-slot=label]')]
  .filter(e => e.getBoundingClientRect().width > 0).map(e => e.innerText.trim()).filter(Boolean)"""


def run(leg):
    leg.goto("/cron")
    leg.dismiss_first_run()
    leg.goto("/cron")
    leg.wait_for(f"{TITLES}.length > 0", 60, "blueprint rows")
    titles = leg.eval(TITLES)
    leg.record("titles", titles)
    listed = BLUEPRINT in titles
    leg.record("listed", listed)
    leg.shot("blueprint-list")
    if not listed:
        return
    leg.eval(f"""(() => {{ const e = [...document.querySelectorAll('button, [role=button]')]
      .find(e => e.textContent.trim() === {json.dumps(BLUEPRINT)}); e?.scrollIntoView({{block: 'center'}}) }})()""")
    leg.shot("blueprint-row")
    leg.click(BLUEPRINT)
    leg.wait_for(f"{FORM_LABELS}.length > 0", 30, "blueprint form")
    leg.record("form_labels", leg.eval(FORM_LABELS))
    leg.shot("blueprint-form")
