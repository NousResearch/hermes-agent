"""Issue buttons on a kept app (DEV-060): bind, preview, cancel, double click, receipt, revoke.

Synthetic only. Each leg home's ``.env`` must name one disposable loopback receiver through
``HERMES_KEPT_APPS_TEST_ISSUE_API`` before its gateway starts; nothing reaches
GitHub. ``ISSUE_RECEIVER_LOG`` is the receiver's JSON-lines log, the independent readback of what
was actually posted. A build without issue buttons records 0 controls and stops after the shot.

    ISSUE_RECEIVER_LOG=<log> KEEP_APP_VIDEO=<dir> just desktop-rig shoot --run "$RUN" \\
        scripts/desktop_rig/scenarios/kept_app_issue_button.py \\
        --expect "issuehead.after_cancel=0" --expect "issuehead.after_double_click=1"
"""

import importlib.util
import json
import os
import time
from pathlib import Path

_spec = importlib.util.spec_from_file_location("desktop_rig_app_actions", Path(__file__).with_name("app_actions_snapshot.py"))
assert _spec and _spec.loader
_act = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_act)
_keep = _act._keep
click_button, open_card, send, visible = _keep.click_button, _keep.open_card, _keep.send, _keep.visible
type_into, button_center = _act.type_into, _act.button_center

DIALOG = "document.querySelector('[role=\"dialog\"]')"
TRACKER = """<!doctype html><html><head><meta charset="utf-8"><title>Reading tracker (bugs)</title>
<style>body{margin:0;font-family:system-ui,sans-serif;color:#1d2433}
header{padding:18px 24px;background:#7a2f3b;color:#fff} h1{margin:0;font-size:22px}
li{margin:6px 0}</style></head><body>
<header><h1>Bug tracker</h1><div>Issues for the release</div></header>
<ul><li>Crash on save</li><li>Slow search</li></ul>
<script>
for (const type of ['apps.issue.file', 'hermes-kept-app-action', 'hermes-kept-app-entries']) {
  parent.postMessage({type, id: 'x', binding: 'guess', title: 'Forged by page', request_id: 'forged-000001'}, '*')
}
</script></body></html>"""


def hits() -> list:
    log = Path(os.environ["ISSUE_RECEIVER_LOG"])
    return [json.loads(line) for line in log.read_text(encoding="utf-8-sig").splitlines() if line.strip()] if log.exists() else []


def issues_store(leg) -> dict:
    home = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "apps"
    files = sorted(home.glob("*/issues.json"))
    return json.loads(files[-1].read_text(encoding="utf-8-sig")) if files else {}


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
    start = len(hits())
    (leg.out_dir.parent / "reply.txt").write_text(_act.reply(TRACKER), encoding="utf-8")
    leg.goto("/")
    leg.dismiss_first_run()
    send(leg, f"Make me a bug tracker r{int(time.time())}")
    open_card(leg, 1)
    leg.click(selector='[data-slot="keep-as-app"]')
    leg.wait_for(visible('[data-slot="keep-app-form"]'), 30, "the Keep as app dialog")
    click_button(leg, "Keep app", DIALOG)
    leg.wait_text("App kept", 30)

    leg.goto("/artifacts?tab=apps")
    leg.wait_for(visible('[data-slot="kept-apps"] [data-app-id]'), 60, "the kept app in Library")
    leg.eval("document.querySelector('[data-slot=\"kept-apps\"] [data-app-id]').click()")
    leg.wait_for(visible('[data-slot="kept-app-view"] iframe'), 30, "the kept app")
    leg.hold(4.0)
    controls = leg.eval("document.querySelectorAll('[data-slot=\"kept-app-issue-bind\"]').length")
    leg.record("issue_controls", controls)
    leg.shot("app-opened")
    if not controls:
        leg.record("after_cancel", len(hits()) - start)
        leg.record("after_double_click", len(hits()) - start)
        leg.hold(2.0)
        return

    # Bind: the dialog names the host and agent before Approve is pressed.
    leg.click(selector='[data-slot="kept-app-issue-bind"]')
    leg.wait_for(visible('[data-slot="kept-app-issue-repo"]'), 30, "the bind dialog")
    type_into(leg, '[data-slot="kept-app-issue-label"]', "File issue")
    type_into(leg, '[data-slot="kept-app-issue-repo"]', "acme/tracker")
    bind_text = leg.eval(f"{DIALOG}.innerText")
    leg.record("bind_names_loopback", "127.0.0.1:" in bind_text and "github.com" not in bind_text)
    leg.hold(1.0)
    leg.shot("bind-dialog")
    if "127.0.0.1:" not in bind_text:
        raise AssertionError("bind dialog does not name the loopback receiver; refusing to approve")
    click_button(leg, "Approve", DIALOG)
    leg.wait_for(visible("[data-issue-button]"), 30, "the issue button")
    leg.record("bound_api_loopback", all(b.get("api", "").startswith("http://127.0.0.1:")
                                         for b in issues_store(leg).get("bindings", [])))
    leg.hold(1.0)

    # Cancel at the preview: nothing is posted.
    leg.click(selector="[data-issue-button]")
    leg.wait_for(visible('[data-slot="kept-app-issue-title"]'), 30, "the issue form")
    type_into(leg, '[data-slot="kept-app-issue-title"]', "Should not be filed")
    click_button(leg, "Review", DIALOG)
    leg.wait_for(visible('[data-slot="kept-app-issue-preview"]'), 30, "the preview")
    leg.hold(1.0)
    leg.shot("preview-cancel")
    click_button(leg, "Cancel", DIALOG)
    leg.hold(2.0)
    leg.record("after_cancel", len(hits()) - start)

    # A real double click on File issue posts one issue.
    leg.wait_for("!document.querySelector('[role=\"dialog\"]')", 15, "dialogs closed")
    leg.click(selector="[data-issue-button]")
    leg.wait_for(visible('[data-slot="kept-app-issue-title"]'), 30, "the issue form")
    type_into(leg, '[data-slot="kept-app-issue-title"]', "Crash on save")
    type_into(leg, '[data-slot="kept-app-issue-body"]', "Seen in the release tracker.")
    click_button(leg, "Review", DIALOG)
    leg.wait_for(visible('[data-slot="kept-app-issue-preview"]'), 30, "the preview")
    leg.record("preview_text", leg.eval(f"{DIALOG}.innerText"))
    leg.hold(1.0)
    leg.shot("preview")
    x, y = button_center(leg, "File issue")
    for count in (1, 2):
        for kind in ("mousePressed", "mouseReleased"):
            leg.cdp("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=count)
    leg.wait_text("Filed acme/tracker #", 30)
    leg.hold(2.0)
    leg.shot("filed")
    posted = hits()[start:]
    leg.record("after_double_click", len(posted))
    leg.record("posted", [(h["path"], h["title"], h["auth"]) for h in posted])

    # The shared snapshot, taken while the button is still bound, carries none of it.
    leg.click(selector='[data-slot="kept-app-snapshot"]')
    leg.wait_for(visible('[data-slot="kept-app-snapshot-panel"]'), 30, "the snapshot dialog")
    snap = leg.eval("""(async () => { const s = await import('/src/store/kept-apps.ts');
        const id = document.querySelector('[data-slot="kept-apps"] [data-app-id]')?.dataset.appId
          ?? s.$keptApps.get().apps[0].id;
        const r = await s.exportKeptAppSnapshot(s.currentKeptAppsOwner(), id); return r.html })()""")
    store = issues_store(leg)
    # Host records only: the page's own markup (its forged message types) is the author's text.
    leaked = [w for w in ("acme/tracker", "File issue", "127.0.0.1",
                          *[r.get("id", "") for r in store.get("receipts", {}).values()],
                          *[b.get("id", "") for b in store.get("bindings", [])]) if w and w in snap]
    leg.record("snapshot_bindings_active", len(store.get("bindings", [])))
    leg.record("snapshot_leaks", leaked)
    if out := os.environ.get("SNAPSHOT_OUT"):
        Path(out).write_text(snap, encoding="utf-8")
    click_button(leg, "Cancel", DIALOG)
    leg.hold(1.0)

    # Receipts, then revoke (asks first).
    leg.wait_for("!document.querySelector('[role=\"dialog\"]')", 15, "dialogs closed")
    leg.click(selector='[data-slot="kept-app-issue-receipts"]')
    leg.wait_for(visible("[data-issue-receipt]"), 30, "the receipts")
    leg.record("receipts", leg.eval("[...document.querySelectorAll('[data-issue-receipt]')].map(e => e.innerText)"))
    leg.record("receipt_links", leg.eval(f"{DIALOG}.querySelectorAll('a').length"))
    leg.hold(1.0)
    leg.shot("receipts")
    leg.eval("[...document.querySelectorAll('[data-issue-binding] button')].find(b => b.innerText.trim() === 'Revoke').click()")
    leg.wait_text("will no longer file issues", 30)
    leg.shot("revoke-confirm")
    click_button(leg, "Revoke", "[...document.querySelectorAll('[role=\"dialog\"]')].at(-1)")
    leg.hold(2.0)
    leg.record("bindings_after_revoke", len(issues_store(leg).get("bindings", [])))
    leg.record("receipts_after_revoke", len(issues_store(leg).get("receipts", {})))
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.hold(1.5)
    leg.record("issue_buttons_after_revoke", leg.eval("document.querySelectorAll('[data-issue-button]').length"))
    leg.shot("after-revoke")

    leg.record("final_posts", len(hits()) - start)
