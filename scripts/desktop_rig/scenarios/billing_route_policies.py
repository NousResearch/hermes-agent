"""Settings > Billing: "Who pays at a limit" for each configured route.

Seed each leg's home first with a primary, worker and fallbacks (fake keys only), e.g. a Claude
OAuth-shaped ANTHROPIC_TOKEN primary, an OpenRouter-key fallback and a local fallback, then:

    just desktop-rig shoot scripts/desktop_rig/scenarios/billing_route_policies.py --run <id> \\
        --expect "head.section=Who pays at a limit"

Records the section heading (None when the page has no such section) and every route row title.
"""

SECTION = "Who pays at a limit"
HAS_SECTION = f"document.body.innerText.includes({SECTION!r})"
ROW_TITLES = """[...document.querySelectorAll('[data-slot="settings-row"]')]
  .filter(e => e.getBoundingClientRect().width > 0)
  .map(e => e.querySelector('.font-medium span')?.innerText.trim() ?? '')
  .filter(t => / · /.test(t))"""
SCROLL_TO = f"""(() => {{
  const el = [...document.querySelectorAll('h2, h3, [data-slot="settings-group-title"], span')]
    .find(e => e.innerText && e.innerText.trim() === {SECTION!r});
  if (el) el.scrollIntoView({{block: 'start'}});
  return Boolean(el);
}})()"""


def run(leg):
    leg.switch_machine(None)
    leg.goto("/settings?tab=billing")
    leg.wait_for("document.body.innerText.length > 200", 30, "Billing page")
    leg.shot("billing-top")
    try:
        leg.wait_for(HAS_SECTION, 20, SECTION)
    except TimeoutError:  # the base leg has no such section: record that, keep its shot
        leg.record("section", None)
        leg.record("routes", [])
        return
    leg.record("section", SECTION)
    leg.record("routes", leg.eval(ROW_TITLES))
    leg.eval(SCROLL_TO)
    leg.shot("billing-route-policies")
