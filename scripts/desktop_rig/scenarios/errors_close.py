"""Errors that need nothing close by themselves and are kept in Notifications.

`/profile` with an agent that does not exist is refused for real; a setting saved while the agent's home is
read-only really fails. Records what is still on screen after the time a person has, with the pointer or the
keyboard on it, with the window unfocused, when the same one comes up again, and what Notifications holds:

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/errors_close.py \\
        --expect "before.after_time=1" --expect "head.after_time=0" --expect "head.unsaved_after_time=1"
"""

import json
import time

from scripts.desktop_rig.scenarios.ask_about_error import ASK, DISMISS, DRAFT, home_of
from scripts.desktop_rig.scenarios.palette_ask_hermes import enter

OPEN = "import('/src/store/notifications.ts').then(m => m.$notifications.get().filter(n => /error|warning/.test(n.kind)).length)"
REGION = "document.querySelector('.hermes-toast-region')"
CARD = ".hermes-toast-region [data-stack-active=true] [role=alert]"
TRAY = "document.querySelector('[data-slot=notification-tray]')"
SECONDS = 14


RAISED = ("import('/src/store/notifications.ts').then(m => m.$notifications.get()"
          ".some(n => n.message.includes(%s) && n.createdAt >= %s))")


def refuse(leg, name: str) -> None:
    since = leg.eval("Date.now()")
    leg.click(selector='[data-slot="composer-rich-input"]')
    leg.cdp("Input.insertText", text=f"/profile {name}")
    time.sleep(0.8)
    enter(leg)
    # From the list, not the screen: a new one waits behind the one being read.
    leg.wait_for(RAISED % (json.dumps(name), since), 20, f"the refusal of {name}")


def move(leg, x: float, y: float) -> None:
    leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)


def onto_card(leg) -> None:
    x, y = leg.eval(f"(() => {{ const r = document.querySelector({json.dumps(CARD)}).getBoundingClientRect(); return [r.x + 60, r.y + 12] }})()")
    move(leg, x, y)


def left_after(leg, seconds: float) -> int:
    leg.hold(seconds)
    return leg.eval(OPEN)


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()
    leg.eval("import('/src/store/notifications.ts').then(m => { m.clearNotifications(); return 1 })")
    move(leg, 700, 300)

    leg.start_video(leg.out_dir / f"{leg.name}-flow")
    refuse(leg, "gardener")
    move(leg, 700, 300)
    leg.record("toast", leg.eval(f"({REGION}).innerText"))
    leg.shot("1-error")
    leg.record("after_time", left_after(leg, SECONDS))
    leg.shot("2-after-its-time")
    leg.stop_video()

    if leg.eval(OPEN):
        # Without the change every failure stays, the same one again beside itself.
        refuse(leg, "gardener")
        refuse(leg, "plumber")
        leg.record("repeat_and_others", left_after(leg, SECONDS))
        leg.shot("3-several")
        leg.click(selector='[data-nav-spot="notifications"]')
        leg.record("tray", leg.eval(f"({TRAY}).innerText"))
        leg.shot("4-notifications")
        return

    refuse(leg, "plumber")
    onto_card(leg)
    leg.record("under_pointer", left_after(leg, SECONDS))
    leg.shot("3-under-pointer")
    move(leg, 700, 300)
    leg.record("just_after_pointer", left_after(leg, 1.5))
    leg.record("after_pointer", left_after(leg, SECONDS))

    refuse(leg, "carpenter")
    leg.eval(f"(document.querySelector({json.dumps(CARD)}).querySelector('button').focus(), 1)")
    leg.record("under_keyboard", left_after(leg, SECONDS))
    leg.eval("(document.activeElement.blur(), 1)")

    # The person minimizes the window with an error up, and comes back later.
    leg.wait_for(f"{OPEN}.then(n => n === 0)", 30, "the last one gone")
    refuse(leg, "painter")
    move(leg, 700, 300)
    leg.cdp("Emulation.setFocusEmulationEnabled", enabled=False)
    leg.eval("window.hermesDesktop.windowControls.minimize() ?? 0")
    leg.hold(1)
    seen = "[document.visibilityState, document.hasFocus()]"
    leg.record("window_when_away", leg.eval(seen))
    leg.record("while_away", left_after(leg, 2 * SECONDS))
    leg.record("window_before_return", leg.eval(seen))
    leg.cdp("Emulation.setFocusEmulationEnabled", enabled=True)
    leg.hold(1)
    leg.record("window_on_return", leg.eval(seen))
    leg.record("on_return", leg.eval(OPEN))
    leg.record("after_return", left_after(leg, SECONDS))

    refuse(leg, "gardener")
    leg.hold(6)
    refuse(leg, "gardener")
    move(leg, 700, 300)
    leg.record("repeat_shown", leg.eval(f"({REGION}).innerText"))
    leg.shot("4-repeat")
    leg.record("repeat_restarts", left_after(leg, 6))
    refuse(leg, "plumber")
    leg.record("different_ones", leg.eval(OPEN))
    move(leg, 700, 300)
    leg.shot("5-several")
    leg.record("several_after_time", left_after(leg, 2 * SECONDS + 4))

    # Reaching for the button in its last second: it waits, and the press counts.
    refuse(leg, "welder")
    move(leg, 700, 300)
    leg.hold(8.5)
    onto_card(leg)
    leg.record("reached_in_time", left_after(leg, 5))
    leg.eval(f"(({ASK}).dataset.rigAsk = '1', 1)")
    leg.click(selector="[data-rig-ask]")
    leg.wait_for(f"({DRAFT}).includes('welder')", 30, "the question")
    leg.record("asked_from_message", leg.eval(OPEN))

    # A change that was not saved waits for the person.
    home = home_of(leg)
    leg.goto("/settings?tab=config:voice")
    leg.wait_for("!!document.querySelector('[role=switch]:not([disabled])')", 60, "the settings")
    home.chmod(0o500)
    try:
        leg.click(selector="[role=switch]:not([disabled])")
        leg.wait_for(f"!!document.querySelector({json.dumps(CARD)})", 30, "the error")
    finally:
        home.chmod(0o700)
    move(leg, 700, 300)
    leg.record("unsaved_after_time", left_after(leg, 2 * SECONDS))
    leg.shot("6-unsaved-stays")
    leg.eval(DISMISS)

    leg.goto("/")
    leg.start_video(leg.out_dir / f"{leg.name}-tray")
    leg.click(selector='[data-nav-spot="notifications"]')
    leg.hold(2)
    leg.record("tray", leg.eval(f"({TRAY}).innerText"))
    leg.record("tray_unread", leg.eval(f"({TRAY}).querySelectorAll('[data-category=error][data-unread]').length"))
    leg.shot("7-notifications")
    leg.click(selector="[data-category=error] button[aria-label=Copy]")
    leg.record("unread_after_copy", leg.eval(f"({TRAY}).querySelectorAll('[data-category=error][data-unread]').length"))
    leg.hold(1)
    leg.click(selector="[data-category=error] button:not([aria-label])")
    leg.wait_for(f"({DRAFT}).includes('No agent named')", 30, "the question from Notifications")
    leg.record("asked_from_notifications", leg.eval(DRAFT))
    leg.hold(1)
    leg.stop_video()
