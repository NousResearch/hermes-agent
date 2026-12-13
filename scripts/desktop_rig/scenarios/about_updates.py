"""Settings > About & Updates with the window switched to a saved machine.

Shoots the page on This device, then again after switching the window to MACHINE, and
records every row title so a PR can assert what the window-machine row reads:

    just desktop-rig shoot scripts/desktop_rig/scenarios/about_updates.py \
        --expect "main.window_machine_row=Connected machine" --expect "head.window_machine_row=Cloud box"
"""

MACHINE = "Cloud box"
ROW_TITLES = """[...document.querySelectorAll('[data-slot="settings-row"]')]
  .filter(e => e.getBoundingClientRect().width > 0)
  .map(e => e.querySelector('.font-medium span')?.innerText.trim() ?? '')"""

DESKTOP_APP_DESCRIPTION = """[...document.querySelectorAll('[data-slot="settings-row"]')]
  .find(e => e.querySelector('.font-medium span')?.innerText.trim() === 'Desktop app')
  ?.querySelector('.font-medium + div')?.innerText.trim() ?? null"""


def run(leg):
    # A previous shoot on this rig left the window on MACHINE: start from This device.
    leg.switch_machine(None)
    leg.goto("/settings?tab=about")
    leg.wait_for(f"{ROW_TITLES}.length > 0", 30, "About rows")
    leg.record("rows_this_device", leg.eval(ROW_TITLES))
    leg.shot("about-this-device")
    leg.switch_machine(MACHINE)
    leg.goto("/settings?tab=about")
    leg.wait_for(f"{ROW_TITLES}.length > 0", 30, "About rows")
    rows = leg.eval(ROW_TITLES)
    leg.record("rows_on_machine", rows)
    # The Version group lists this app, then the machine the window is on.
    leg.record("window_machine_row", rows[rows.index("Desktop app") + 1])
    leg.record("desktop_app_row", leg.eval(DESKTOP_APP_DESCRIPTION))
    leg.shot("about-on-machine")
