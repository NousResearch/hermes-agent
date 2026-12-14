"""What a routine costs: the schedule preview, the run history's Usage column and Settings ▸ Usage.

Needs routines with history in each leg's home, seeded after ``up`` (synthetic data only; each
leg's job ids go in through the environment, keyed by leg name):

    ROUTINE_COST_JOBS='{"head": {"inbox_big": "...", "inbox_small": "...", "watcher": "..."}, "main": {...}}' \\
    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_cost.py \\
        --expect "head.sheet_big_has_checks=True" --expect "head.usage_rows=4"

Records, per leg: each sheet's cost lines (none on a tree without the preview), the run table's
header and first Usage cell, the routine's period line, and the Routines card's rows on Usage.
"""

import json
import os
import time

JOBS_BY_LEG = json.loads(os.environ.get("ROUTINE_COST_JOBS", "{}"))
JOBS: dict = {}

STORE = "(async () => {{ const s = await import('/src/app/routines/routines-store.ts'); {body}; return true }})()"

PREVIEW = """[...document.querySelectorAll('[data-routine-cost] p')].map(p => p.innerText)"""

SHEET = """!!document.querySelector('.routines-sheet h2')"""


def _select(leg, job: str) -> None:
    ref = json.dumps({"id": JOBS[job], "profile": "default"})
    leg.eval(STORE.format(body=f"s.closeRoutineSheet(); s.selectRoutine({ref})"))


def _sheet(leg, job: str, label: str) -> None:
    ref = json.dumps({"id": JOBS[job], "profile": "default"})
    leg.eval(STORE.format(body=f"s.openRoutineSheet({{ mode: 'edit', ref: {ref} }})"))
    leg.wait_for(SHEET, 30, "the routine sheet")
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline and not leg.eval(f"{PREVIEW}.length"):
        time.sleep(0.5)
    time.sleep(1.5)
    lines = leg.eval(PREVIEW)
    leg.record(f"sheet_{label}", lines)
    leg.record(f"sheet_{label}_has_checks", any("checks in the next 24 hours" in line for line in lines))
    leg.shot(f"sheet-{label}")
    leg.eval(STORE.format(body="s.closeRoutineSheet()"))
    time.sleep(1)


def run(leg):
    JOBS.clear()
    JOBS.update(JOBS_BY_LEG[leg.name])
    leg.switch_machine(None)
    leg.goto("/cron")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()
    leg.wait_text("Inbox check", 60)

    _select(leg, "inbox_big")
    leg.wait_for("!!document.querySelector('.routines-runs-table')", 60, "the run history")
    time.sleep(3)
    leg.record("runs_header", leg.eval("[...document.querySelectorAll('.routines-runs-table th')].map(th => th.innerText)"))
    leg.record("runs_first_usage", leg.eval("document.querySelector('[data-run-usage]')?.innerText ?? null"))
    leg.record("routine_spend", leg.eval("document.querySelector('[data-routine-spend]')?.innerText ?? null"))
    leg.shot("routine-runs")

    _sheet(leg, "inbox_big", "big")
    _sheet(leg, "inbox_small", "small")
    _sheet(leg, "watcher", "watcher")

    leg.goto("/settings?tab=usage")
    leg.dismiss_first_run()
    leg.wait_for("!!document.querySelector('.usage-settings-toolbar')", 60, "the Usage page")
    time.sleep(4)
    rows = leg.eval(
        "[...document.querySelectorAll('[data-usage-routines] tbody tr.usage-routines-row')].map(tr => tr.innerText)"
    )
    leg.record("usage_rows", len(rows))
    leg.record("usage_table", rows)
    leg.eval("document.querySelector('[data-usage-routines]')?.scrollIntoView({ block: 'start' })")
    time.sleep(1)
    leg.shot("usage-routines")
    if rows:
        leg.eval("[...document.querySelectorAll('[data-usage-routines] button')].find(b => b.innerText === 'Pause')?.click()")
        time.sleep(1)
        leg.record("pause_confirm", leg.eval("document.querySelector('.usage-routines-confirm')?.innerText ?? null"))
        leg.shot("usage-pause-confirm")
        leg.eval("[...document.querySelectorAll('.usage-routines-confirm button')].find(b => b.innerText === 'Keep running')?.click()")
