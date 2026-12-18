"""Rotate one webhook route's secret from the Webhooks page.

Seeds two synthetic routes into the leg's home, opens Webhooks, and records whether the
page offers "Rotate secret". Where it does, confirms the rotation through the dialog, reads
the one-time secret, checks it against the leg's subscription store and the list response,
then closes the dialog and checks the secret left the page:

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/webhook_rotate_secret.py \\
        --expect "main.rotate_button=False" --expect "head.rotate_button=True" \\
        --expect "head.store_matches=True" --expect "head.list_has_secret=False" \\
        --expect "head.secret_gone_after_close=True"
"""

import json
import time

ROUTES = {
    "demo-push": {"description": "Synthetic push events", "events": ["push"], "deliver": "log"},
    "ci-alerts": {"description": "Synthetic CI failures", "events": ["workflow_run"], "deliver": "log"},
}

HAS_ROTATE = """[...document.querySelectorAll('button')].some(e => e.getBoundingClientRect().width > 0
    && e.innerText.trim().toLowerCase() === 'rotate secret')"""
DIALOG_TEXT = """(() => { const d = [...document.querySelectorAll('[role=dialog],[role=alertdialog]')]
    .filter(e => e.getBoundingClientRect().width > 0).pop(); return d ? d.innerText : '' })()"""


def seed(leg) -> dict:
    home = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"
    if not home.is_dir():
        raise RuntimeError(f"[{leg.name}] no leg home at {home}")
    config = home / "config.yaml"
    text = config.read_text(encoding="utf-8-sig")
    if "webhook:" not in text:
        config.write_text(text.rstrip("\n") + "\nplatforms:\n  webhook:\n    enabled: true\n", encoding="utf-8")
    store = home / "webhook_subscriptions.json"
    subs = {name: {**route, "secret": f"seed-{leg.name}-{name}", "prompt": "", "skills": [],
                   "deliver_only": False, "enabled": True, "signature": "generic",
                   "created_at": "2026-12-01T00:00:00Z"} for name, route in ROUTES.items()}
    store.write_text(json.dumps(subs, indent=2), encoding="utf-8")
    store.chmod(0o600)
    return {"store": store}


def run(leg):
    paths = seed(leg)
    leg.goto("/webhooks")
    leg.dismiss_first_run()
    leg.goto("/webhooks")
    leg.wait_text("demo-push", 90)
    leg.wait_text("ci-alerts", 30)
    time.sleep(1.5)

    has_rotate = bool(leg.eval(HAS_ROTATE))
    leg.record("rotate_button", has_rotate)
    leg.shot("list")
    if not has_rotate:
        return

    leg.click("Rotate secret")
    leg.wait_for(f"{DIALOG_TEXT}.includes('old secret stops working immediately')", 20, "the rotate confirm dialog")
    dialog = leg.eval(DIALOG_TEXT)
    leg.record("confirm_names_route", "demo-push" in dialog)
    leg.shot("confirm")

    leg.click("Rotate secret")  # the dialog's confirm: the portal renders after the page button
    leg.wait_for(f"{DIALOG_TEXT}.includes('Secret rotated')", 30, "the one-time secret dialog")
    shown = leg.eval("""(() => { const d = [...document.querySelectorAll('[role=dialog]')]
        .filter(e => e.getBoundingClientRect().width > 0).pop();
        const v = d && d.querySelector('.font-mono'); return v ? v.innerText.trim() : '' })()""")
    stored = json.loads(paths["store"].read_text(encoding="utf-8-sig"))["demo-push"]["secret"]
    leg.record("store_matches", bool(shown) and shown == stored and not shown.startswith("seed-"))
    listing = leg.eval("""(async () => JSON.stringify(await window.hermesDesktop.api({path: '/api/webhooks'})))()""")
    leg.record("list_has_secret", bool(shown) and shown in listing)
    leg.shot("secret")

    leg.click("Done")
    leg.wait_for(f"!document.body.innerText.includes({json.dumps(shown)})", 10, "the secret to leave the page")
    leg.record("secret_gone_after_close", True)
    leg.shot("closed")
