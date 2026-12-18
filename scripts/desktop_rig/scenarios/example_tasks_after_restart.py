"""After a full app restart (`just desktop-rig restart`), the example tasks come back as they were.

Run example_tasks.py (it dismisses "plan_checklist"), then `restart`, then this:

    just desktop-rig shoot scripts/desktop_rig/scenarios/example_tasks_after_restart.py \\
        --expect "head.after_restart_ids=summarize_file,compare_options" --expect "head.dismissed_stays_gone=True"
"""

import time

EXAMPLES = '[data-slot="example-tasks"] [data-example]'


def run(leg):
    leg.record("main_process_started_ms", leg.eval("Math.round(performance.timeOrigin)"))
    leg.goto("/")
    # The guidance ledger is a UI preference the relaunched app reads back after the shell paints.
    try:
        leg.wait_for(f"document.querySelectorAll('{EXAMPLES}').length > 0", 30, "the example row")
    except TimeoutError:
        pass  # recorded as 0 below
    time.sleep(1.5)
    shown = leg.eval(f"[...document.querySelectorAll('{EXAMPLES}')].map(e => e.dataset.example)")
    leg.record("after_restart", shown)
    leg.record("after_restart_count", len(shown))
    # The exact two left after example_tasks.py dismissed plan_checklist, in their fixed order.
    leg.record("after_restart_ids", ",".join(shown))
    # Only meaningful with examples on screen: an empty row would pass it vacuously.
    leg.record("dismissed_stays_gone", bool(shown) and "plan_checklist" not in shown)
    leg.record("ledger", leg.eval("(async () => (await import('/src/store/guidance-ledger.ts')).$guidanceLedger.get())()"))
    leg.shot("after-restart")
