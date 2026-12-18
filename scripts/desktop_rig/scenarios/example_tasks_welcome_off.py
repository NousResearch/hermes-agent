"""Example tasks asked for while the Welcome screen is off (Settings > Appearance).

Turns the Welcome screen off through its Settings row, asks for the examples from the Notifications
tray, and records whether the new chat shows them (head) or nothing at all while the tray stops
offering them (main). Turns the Welcome screen back on at the end. Run it first on a fresh `up`
(it never edits the guidance ledger), so all three examples show:

    just desktop-rig shoot scripts/desktop_rig/scenarios/example_tasks_welcome_off.py \\
        --expect "head.clean_start=True" --expect "head.welcome_off=True" \\
        --expect "head.examples_with_welcome_off=3"
"""

import time

EXAMPLES = '[data-slot="example-tasks"] [data-example]'
SWITCH = """(() => {
  let node = [...document.querySelectorAll('body *')]
    .find(e => e.children.length === 0 && e.textContent.trim() === 'Welcome screen');
  while (node && !node.querySelector('[role="switch"], input[type="checkbox"]')) node = node.parentElement;
  return node ? node.querySelector('[role="switch"], input[type="checkbox"]') : null;
})()"""
CHECKED = f"(s => s.getAttribute('aria-checked') === 'true' || s.checked === true)({SWITCH})"


def _welcome(leg, on: bool) -> str:
    """Flip the Welcome screen row in Settings; returns how it was flipped."""
    leg.goto("/settings")
    time.sleep(1.5)
    try:
        # The Appearance card is a button holding its title and a description line.
        leg.eval("""[...document.querySelectorAll('body *')]
            .find(e => e.children.length === 0 && e.textContent.trim() === 'Appearance').closest('button').click()""")
        leg.wait_for(f"!!{SWITCH}", 20, "the Welcome screen row")
    except (RuntimeError, TimeoutError):  # no such card or row on this leg's Settings
        leg.eval(f"""(async () => {{ const s = await import('/src/store/intro-splash.ts');
            s.setIntroSplash({str(on).lower()}); return true }})()""")
        return "store"
    leg.eval(f"{SWITCH}.scrollIntoView({{block: 'center'}})")
    if leg.eval(CHECKED) != on:
        leg.eval(f"{SWITCH}.click()")
    time.sleep(0.8)
    leg.shot("welcome-" + ("on" if on else "off"))
    return "settings-row"


def _intro_splash(leg) -> bool:
    return leg.eval("(async () => (await import('/src/store/intro-splash.ts')).$introSplash.get())()")


def run(leg):
    leg.record("flipped_by", _welcome(leg, False))
    leg.record("welcome_off", _intro_splash(leg) is False)
    # The ledger is only read, never edited: run it on a fresh `up`, before the examples are answered.
    ledger = leg.eval("(async () => (await import('/src/store/guidance-ledger.ts')).$guidanceLedger.get())()")
    leg.record("clean_start", "exampleTasks" not in ledger and "dismissedExamples" not in ledger)
    leg.goto("/")
    time.sleep(1.5)
    leg.record("greeting_shown", leg.eval("!!document.querySelector('.discovery-landing-greeting')"))

    leg.click(selector='[data-nav-spot="notifications"]')
    leg.wait_for("!!document.querySelector('[data-slot=\"notification-tray\"]')", 15, "the tray")
    time.sleep(0.8)
    offers = leg.eval("document.querySelector('[data-slot=\"notification-tray\"]').innerText.includes('Show example tasks')")
    leg.record("tray_offers", offers)
    if offers:
        leg.click("Show example tasks")
    time.sleep(1.5)
    shown = leg.eval(f"[...document.querySelectorAll('{EXAMPLES}')].map(e => e.dataset.example)")
    leg.record("examples_with_welcome_off", len(shown))
    leg.record("shown", shown)
    leg.record("tray_offers_after", leg.eval(
        "!!document.querySelector('[data-slot=\"notification-tray\"]')?.innerText.includes('Show example tasks')"))
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    time.sleep(0.8)
    leg.shot("welcome-off-examples")

    _welcome(leg, True)
    leg.record("welcome_restored", _intro_splash(leg) is True)
    leg.goto("/")
    time.sleep(1.0)
