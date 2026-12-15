"""Settings > Providers > Local Models: the catalog's per-build labels before any download.

Records, for every catalog row, its title and the evidence labels it carries (images, testing),
then shoots the catalog with the text-only row in view:

    just desktop-rig shoot scripts/desktop_rig/scenarios/local_models_catalog.py \\
        --expect "head.text_only_row=Text only,Not yet tested"
"""

CHOOSE = """[...document.querySelectorAll('button')].find(b => /let me choose/i.test(b.innerText))"""

ROWS = """[...document.querySelectorAll('[data-slot="settings-row"]')]
  .filter(r => r.querySelector('button') && /GB/.test(r.innerText) && /context/i.test(r.innerText))"""

EVIDENCE = f"""{ROWS}.map(r => ({{
  title: (r.querySelector('.font-medium span') ?? r).innerText.split('\\n')[0].trim(),
  evidence: [...r.querySelectorAll('[data-slot="local-model-evidence"]')].map(e => e.innerText.trim())
}}))"""

TEXT_ONLY_ROW = f"""(() => {{
  const row = {ROWS}.find(r => /deepseek/i.test(r.innerText));
  if (!row) return null;
  row.scrollIntoView({{ block: 'center' }});
  return [...row.querySelectorAll('[data-slot="local-model-evidence"]')].map(e => e.innerText.trim()).join(',');
}})()"""


def run(leg):
    leg.goto("/settings?tab=providers&pview=local")
    leg.dismiss_first_run()
    leg.wait_for(f"{ROWS}.length > 0 || !!{CHOOSE}", 90, "catalog or quickstart card")
    if leg.eval(f"!!{CHOOSE}"):
        leg.eval(f"{CHOOSE}.click()")
    leg.wait_for(f"{ROWS}.length > 0", 60, "catalog rows")
    leg.record("rows", leg.eval(EVIDENCE))
    leg.record("text_only_row", leg.eval(TEXT_ONLY_ROW) or "")
    leg.shot("local-models-catalog")
