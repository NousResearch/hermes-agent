"""A newcomer's example tasks: absent from the default landing, asked for from the Notifications tray.

On a fresh rig home (a newcomer) this records the default new-chat landing (no example row), opens
the tray and records whether it offers "Show example tasks". When it does (head), it presses it,
records the three examples, picks one (its text lands in the composer and nothing is sent),
dismisses another with its x, reloads the renderer the way a relaunch rebuilds every store, and
records that the dismissed example stayed gone and no fourth one took its place:

    just desktop-rig shoot scripts/desktop_rig/scenarios/example_tasks.py \\
        --expect "head.clean_start=True" --expect "head.default_examples=0" --expect "head.tray_offers=True" \\
        --expect "head.shown_count=3" --expect "head.picked_not_sent=True" \\
        --expect "head.after_dismiss_count=2" --expect "head.after_relaunch_count=2" \\
        --expect "head.dismissed_stays_gone=True"

Run it first on a fresh `up`, before any scenario that finishes turns: two chats with a finished
task retire the examples. It never edits the guidance ledger, so a repeat needs a new `up`.
"""

import json
import time

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE_EDITOR = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
EXAMPLES = '[data-slot="example-tasks"] [data-example]'
SUMMARIZE = "Summarise [file] in five bullet points. Do not change the file."
LEDGER = "(async () => { const g = await import('/src/store/guidance-ledger.ts'); return g.$guidanceLedger.get() })()"


def _examples(leg) -> list[str]:
    return leg.eval(f"[...document.querySelectorAll('{EXAMPLES}')].map(e => e.dataset.example)")


def _draft(leg) -> str:
    return leg.eval(f"({VISIBLE_EDITOR}?.innerText ?? '').replace(/\\u00a0/g, ' ').trim()")


def _relaunch(leg) -> None:
    leg.eval("window.__rigBeforeReload = 1")
    leg.cdp("Page.reload", ignoreCache=False)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            if not leg.eval("window.__rigBeforeReload === 1"):
                break
        except RuntimeError:
            pass
        time.sleep(0.5)
    leg.assert_redesign_shell(90)
    time.sleep(4.0)
    leg.dismiss_first_run()
    leg.goto("/")
    time.sleep(1.5)


def run(leg):
    leg.goto("/")
    time.sleep(1.0)
    leg.dismiss_first_run()
    # The ledger is only read, never edited: a clean start needs a fresh `up` (no example answer yet).
    ledger = leg.eval(LEDGER)
    leg.record("clean_start", "exampleTasks" not in ledger and "dismissedExamples" not in ledger)
    leg.record("newcomer", ledger.get("renameSplash") == "not_applicable")
    leg.record("finished_task_chats", len(ledger.get("finishedTaskChats") or []))
    leg.record("default_examples", len(_examples(leg)))
    leg.shot("landing-default")

    leg.click(selector='[data-nav-spot="notifications"]')
    leg.wait_for("!!document.querySelector('[data-slot=\"notification-tray\"]')", 15, "the tray")
    time.sleep(0.8)
    offers = leg.eval("document.querySelector('[data-slot=\"notification-tray\"]').innerText.includes('Show example tasks')")
    leg.record("tray_offers", offers)
    leg.shot("tray")
    if not offers:
        leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
        leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape", windowsVirtualKeyCode=27)
        return

    leg.click("Show example tasks")
    leg.wait_for(f"document.querySelectorAll('{EXAMPLES}').length > 0", 15, "the example row")
    time.sleep(0.8)
    shown = _examples(leg)
    leg.record("shown", shown)
    leg.record("shown_count", len(shown))
    leg.shot("examples-shown")

    leg.eval(f"{VISIBLE_EDITOR}.focus(); document.execCommand('selectAll'); document.execCommand('delete')")
    route = leg.eval("location.hash")
    leg.click(selector=f'{EXAMPLES}[data-example="summarize_file"] .discovery-example-pick')
    time.sleep(3.0)  # long enough for a send to have cleared the composer and opened the chat
    picked = _draft(leg)
    leg.record("picked_text", picked)
    # Still the same new chat with the text waiting in the composer: nothing was sent.
    leg.record("picked_not_sent", picked == SUMMARIZE and leg.eval("location.hash") == route)
    leg.shot("example-picked")
    leg.eval(f"{VISIBLE_EDITOR}.focus(); document.execCommand('selectAll'); document.execCommand('delete')")

    leg.click(selector=f'{EXAMPLES}[data-example="plan_checklist"] .discovery-example-dismiss')
    time.sleep(0.8)
    after = _examples(leg)
    leg.record("after_dismiss", after)
    leg.record("after_dismiss_count", len(after))
    leg.shot("example-dismissed")

    _relaunch(leg)
    relaunched = _examples(leg)
    leg.record("after_relaunch", relaunched)
    leg.record("after_relaunch_count", len(relaunched))
    leg.record("after_relaunch_ids", ",".join(relaunched))
    leg.record("dismissed_stays_gone", "plan_checklist" not in relaunched)
    leg.record("ledger_after_relaunch", json.loads(json.dumps(leg.eval(LEDGER))))
    leg.shot("after-relaunch")
