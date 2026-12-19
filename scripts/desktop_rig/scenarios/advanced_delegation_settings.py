"""Settings > Plugins with the Advanced Delegation plugin installed, its page, and Model > Subagents.

Seed each leg's fake home first (copy the plugin into ``<home>/.hermes/plugins/`` and
``hermes plugins enable advanced-delegation`` with that home), then:

    just desktop-rig shoot scripts/desktop_rig/scenarios/advanced_delegation_settings.py \\
        --expect "head.plugins_entry=Advanced Delegation" --expect "head.page_has_routing=True" \\
        --expect "head.subagents_has_routing=True" --expect "main.subagents_has_routing=True"
"""

ENTRY = "agent:advanced-delegation"
ROW = f"""(() => {{ const e = document.querySelector('[data-testid="plugin-settings-row-{ENTRY}"]')
  ?? document.querySelector('[data-tour="nav-plugins:{ENTRY}"]');
  return e && e.getBoundingClientRect().width > 0 ? e.innerText.trim() : null }})()"""
ROUTING = """!!document.querySelector('[role="radiogroup"][aria-label="Routing"] [data-mode="model_map"]')"""
PLUGINS_LISTED = """[...document.querySelectorAll('[data-testid^="plugin-settings-row-"]')]
  .map(e => e.innerText.trim())"""


def run(leg):
    leg.switch_machine(None)
    leg.goto("/settings?tab=plugins")
    leg.wait_text("Plugins", 30)
    try:
        leg.wait_for(f"{ROW} !== null", 20, "Advanced Delegation entry")
    except TimeoutError:  # main has no entry: record what the list shows instead
        pass
    leg.record("plugins_listed", leg.eval(PLUGINS_LISTED))
    leg.record("plugins_entry", leg.eval(ROW))
    leg.shot("plugins-list")

    leg.goto("/settings?tab=plugins&agent=advanced-delegation")
    try:
        leg.wait_for(ROUTING, 20, "routing editor on the plugin page")
    except TimeoutError:  # main has no such page: record and shoot what it shows
        pass
    leg.record("page_has_routing", leg.eval(ROUTING))
    leg.shot("plugin-page")

    leg.goto("/settings?tab=config:model&page=delegation")
    leg.wait_for(ROUTING, 30, "routing editor on Model > Subagents")
    leg.record("subagents_has_routing", leg.eval(ROUTING))
    leg.record("subagents_has_defaults", leg.eval("document.body.innerText.includes('Subagent defaults')"))
    leg.shot("model-subagents")
