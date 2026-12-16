"""Approved host buttons and read-only snapshots on a kept app (DEV-059, DEV-060).

The fake model answers with a bug-tracker page (``reply.txt``) whose own script tries to forge
action runs through ``postMessage`` as soon as it loads. The scenario keeps it as an app that
saves entries, opens it from Library → Apps, approves a "Propose issue" button (host-rendered,
beside the page), cancels one confirmation, double-clicks Propose on the next, and exports a
snapshot. ``proposals.json`` on disk is the readback:

    just desktop-rig shoot scripts/desktop_rig/scenarios/app_actions_snapshot.py \\
        --expect "acthead.buttons_before=0" --expect "acthead.after_cancel=0" \\
        --expect "acthead.after_double_click=1" --expect "acthead.after_forgery=1"

``KEEP_APP_VIDEO=<dir>`` records the leg's page into ``<dir>/<leg>/``.
"""

import importlib.util
import json
import os
import time
from pathlib import Path

# Shared driving helpers from the DEV-058 scenario (the rig loads scenarios by file path).
_spec = importlib.util.spec_from_file_location("desktop_rig_keep_as_app", Path(__file__).with_name("keep_as_app.py"))
assert _spec and _spec.loader
_keep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_keep)
click_button, open_card, send, visible = _keep.click_button, _keep.open_card, _keep.send, _keep.visible

TRACKER = """<!doctype html><html><head><meta charset="utf-8"><title>Reading tracker</title>
<style>body{margin:0;font-family:system-ui,sans-serif;color:#1d2433}
header{padding:18px 24px;background:#7a2f3b;color:#fff} h1{margin:0;font-size:22px}
p{padding:0 24px}</style></head><body>
<header><h1>Bug tracker</h1><div>Issues for the release</div></header>
<p id="forge">page script: trying to run the action itself…</p>
<script>
localStorage.setItem('bugs', JSON.stringify(['Crash on save']))
for (const type of ['apps.action.run', 'hermes-kept-app-action', 'hermes-kept-app-entries']) {
  parent.postMessage({type, id: 'x', action: 'propose-issue', value: 'Forged by page',
    request_id: 'forged-000001', channel: 'guess', entries: {proposals: 'forged'}}, '*')
}
document.getElementById('forge').textContent = 'page script: sent 3 forged action messages'
</script></body></html>"""


def reply(page: str) -> str:
    return f"Here is your bug tracker:\n\n```html\n{page}\n```\n"


def proposals(leg) -> list:
    home = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "apps"
    files = sorted(home.glob("*/proposals.json"))
    if not files:
        return []
    return json.loads(files[-1].read_text(encoding="utf-8-sig")).get("items", [])


def type_into(leg, selector: str, text: str) -> None:
    leg.click(selector=selector)
    leg.cdp("Input.insertText", text=text)


def button_center(leg, text: str) -> list:
    return leg.eval(f"""(() => {{ const b = [...document.querySelector('[role="dialog"]').querySelectorAll('button')]
        .find(b => b.innerText.trim() === {json.dumps(text)}); const r = b.getBoundingClientRect();
        return [r.x + r.width / 2, r.y + r.height / 2] }})()""")


def run(leg):
    video = os.environ.get("KEEP_APP_VIDEO")
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg)
    finally:
        (leg.out_dir.parent / "reply.txt").unlink(missing_ok=True)
        if video:
            leg.record("video_frames", str(leg.stop_video()))


def _drive(leg) -> None:
    (leg.out_dir.parent / "reply.txt").write_text(reply(TRACKER), encoding="utf-8")
    leg.goto("/")
    leg.dismiss_first_run()
    send(leg, f"Make me a bug tracker r{int(time.time())}")
    open_card(leg, 1)  # the page's <title> names the frame, as in keep_as_app
    leg.click(selector='[data-slot="keep-as-app"]')
    leg.wait_for(visible('[data-slot="keep-app-form"]'), 30, "the Keep as app dialog")
    # "Saves entries" is the dialog's default upkeep.
    click_button(leg, "Keep app", "document.querySelector('[role=\"dialog\"]')")
    leg.wait_text("App kept", 30)

    leg.goto("/artifacts?tab=apps")
    leg.wait_for(visible('[data-slot="kept-apps"] [data-app-id]'), 60, "the kept app in Library")
    leg.eval("document.querySelector('[data-slot=\"kept-apps\"] [data-app-id]').click()")
    leg.wait_for(visible('[data-slot="kept-app-view"] iframe'), 30, "the kept app")
    leg.hold(2.5)
    leg.record("buttons_before", leg.eval("document.querySelectorAll('[data-app-action]').length"))
    leg.record("after_forgery_before_approval", len(proposals(leg)))
    leg.shot("app-before-approval")

    leg.click(selector='[data-slot="kept-app-approve"]')
    leg.wait_for(visible('[data-slot="kept-app-action-label"]'), 30, "the approve dialog")
    type_into(leg, '[data-slot="kept-app-action-label"]', "Propose issue")
    type_into(leg, '[data-slot="kept-app-action-target"]', "Issues")
    leg.hold(1.0)
    leg.shot("approve-dialog")
    click_button(leg, "Approve", "document.querySelector('[role=\"dialog\"]')")
    leg.wait_for(visible("[data-app-action]"), 30, "the approved button")
    leg.hold(1.0)

    # Cancel writes nothing.
    leg.click(selector="[data-app-action]")
    leg.wait_for(visible('[data-slot="kept-app-action-value"]'), 30, "the confirmation")
    type_into(leg, '[data-slot="kept-app-action-value"]', "Should not be filed")
    leg.record("confirm_text", leg.eval("document.querySelector('[role=\"dialog\"]').innerText"))
    leg.shot("confirm-dialog")
    click_button(leg, "Cancel", "document.querySelector('[role=\"dialog\"]')")
    leg.hold(1.5)
    leg.record("after_cancel", len(proposals(leg)))

    # A real double click on Propose proposes one issue.
    leg.click(selector="[data-app-action]")
    leg.wait_for(visible('[data-slot="kept-app-action-value"]'), 30, "the confirmation")
    type_into(leg, '[data-slot="kept-app-action-value"]', "Crash on save")
    x, y = button_center(leg, "Propose")
    for count in (1, 2):
        for kind in ("mousePressed", "mouseReleased"):
            leg.cdp("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=count)
    leg.wait_text("Proposed on Issues", 30)
    leg.hold(1.5)
    leg.shot("proposed")
    items = proposals(leg)
    leg.record("after_double_click", len(items))
    leg.record("proposed_values", [i.get("value") for i in items])

    # Reopen: the page's load-time forgeries run again and still file nothing. The Library keeps
    # the open app across a route change, so go back to the list the way a user does.
    leg.click(selector=".library-back")
    leg.wait_for(visible('[data-slot="kept-apps"] [data-app-id]'), 60, "the kept app in Library")
    leg.eval("document.querySelector('[data-slot=\"kept-apps\"] [data-app-id]').click()")
    leg.wait_for(visible("[data-app-action]"), 30, "the approved button after reopening")
    leg.hold(3.0)
    leg.record("after_forgery", len(proposals(leg)))

    leg.click(selector='[data-slot="kept-app-snapshot"]')
    leg.wait_for(visible('[data-slot="kept-app-snapshot-panel"]'), 30, "the snapshot dialog")
    leg.hold(1.0)
    leg.record("snapshot_panel", leg.eval(
        "document.querySelector('[data-slot=\"kept-app-snapshot-panel\"]').innerText"))
    leg.shot("snapshot-dialog")
    click_button(leg, "Cancel", "document.querySelector('[role=\"dialog\"]')")
    leg.hold(1.0)
    _review_and_revoke(leg)


def approved_actions(leg) -> list:
    home = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "apps"
    files = sorted(home.glob("*/app.json"))
    if not files:
        return []
    return json.loads(files[-1].read_text(encoding="utf-8-sig")).get("actions") or []


def _review_and_revoke(leg) -> None:
    """Proposed items and revoke (DEV-060 follow-up): the host lists what the buttons proposed and
    revokes a button only after its own confirmation. A build without the list records 0 and stops."""
    present = leg.eval("document.querySelectorAll('[data-slot=\"kept-app-proposals\"]').length")
    leg.record("proposals_button", present)
    if not present:
        leg.shot("no-proposals-list")
        leg.hold(2.0)
        return
    leg.click(selector='[data-slot="kept-app-proposals"]')
    leg.wait_for(visible("[data-proposal]"), 30, "the proposed items list")
    leg.hold(1.5)
    leg.record("listed_proposals", leg.eval(
        "[...document.querySelectorAll('[data-proposal]')].map(e => e.innerText)"))
    leg.record("listed_buttons", leg.eval("document.querySelectorAll('[data-approved-action]').length"))
    leg.shot("proposals-dialog")

    # Revoke asks first: cancelling keeps the button.
    leg.click(selector="[data-revoke-action]")
    leg.wait_text("later presses are refused", 30)
    leg.record("revoke_text", leg.eval("document.querySelector('[role=\"dialog\"]').innerText"))
    leg.shot("revoke-confirm")
    click_button(leg, "Cancel", "document.querySelector('[role=\"dialog\"]')")
    leg.hold(1.5)
    leg.record("actions_after_revoke_cancel", len(approved_actions(leg)))

    leg.wait_for(visible("[data-revoke-action]"), 30, "the proposals list again")
    leg.click(selector="[data-revoke-action]")
    leg.wait_text("later presses are refused", 30)
    click_button(leg, "Revoke", "document.querySelector('[role=\"dialog\"]')")
    leg.wait_for(visible('[data-slot="kept-app-no-actions"]'), 30, "the list without the revoked button")
    leg.hold(1.5)
    leg.shot("after-revoke-list")
    leg.record("actions_after_revoke", len(approved_actions(leg)))
    leg.record("proposals_after_revoke", len(proposals(leg)))
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.hold(1.5)
    leg.record("buttons_after_revoke", leg.eval("document.querySelectorAll('[data-app-action]').length"))
    leg.shot("app-after-revoke")
