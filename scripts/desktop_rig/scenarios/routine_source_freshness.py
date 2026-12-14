"""A morning-brief routine whose script reports how old its source is, run four times.

Each leg creates one script-only routine (no model) that opts in to a same-day freshness rule,
then runs it over yesterday's source, an undated source and today's source, switches the rule to
hold and runs it over yesterday's source again. It shoots the run history, the source tooltip on
the first flagged run, and the routine sheet's Advanced section with the Source freshness choices,
and reads each run's verdict back from the leg's cron/executions.db:

    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_source_freshness.py \\
        --expect "head.outcomes=Held: stale source|Succeeded|Succeeded Source undated|Succeeded Stale source" \\
        --expect "head.ledger=stale/held|fresh|unknown|stale"
"""

import json
import sqlite3
import time
from datetime import datetime, timedelta

SCRIPT = "rig-brief.sh"
SOURCE = "rig-brief-source.txt"
ROWS = "[...document.querySelectorAll('.routines-runs-row')]"
OUTCOMES = f"{ROWS}.map(r => r.querySelector('td:nth-child(3)').innerText.replace(/\\s+/g, ' ').trim())"


def _home(leg):
    return leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"


def _declare(leg, declaration) -> None:
    """What the next run's source says about its age: a last-line JSON object, or nothing."""
    line = json.dumps(declaration) if declaration is not None else ""
    (_home(leg) / "scripts" / SOURCE).write_text(line + "\n", encoding="utf-8")


def _api(leg, body: str):
    return leg.eval(f"(async () => {{ const api = await import('/src/hermes.ts'); {body} }})()")


def _run(leg, job_id: str) -> None:
    _api(leg, f"await api.triggerCronJob({json.dumps(job_id)}); return true")
    time.sleep(1.2)  # one run per second: output docs and run rows are keyed by the second


def _ledger(leg, job_id: str) -> str:
    with sqlite3.connect(f"file:{_home(leg) / 'cron' / 'executions.db'}?mode=ro", uri=True) as conn:
        cols = {row[1] for row in conn.execute("pragma table_info(executions)")}
        if "freshness" not in cols:
            return "no freshness column"
        rows = conn.execute("select freshness from executions where job_id = ? order by claimed_at desc",
                            (job_id,)).fetchall()
    verdicts = []
    for (raw,) in rows:
        record = json.loads(raw) if raw else {}
        verdicts.append(record.get("verdict", "-") + ("/held" if record.get("held") else ""))
    return "|".join(verdicts)


def run(leg):
    # An earlier shoot can leave the sheet open on its own routine.
    leg.eval("""(async () => { const s = await import('/src/app/routines/routines-store.ts');
        s.closeRoutineSheet(); s.selectRoutine(null); return true })()""")
    leg.goto("/")
    leg.dismiss_first_run()
    scripts = _home(leg) / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / SCRIPT).write_text(
        "#!/usr/bin/env bash\n"
        'here="$(cd "$(dirname "$0")" && pwd)"\n'
        "echo 'Headlines: the council approves the riverside bike lane.'\n"
        f'cat "$here/{SOURCE}"\n',
        encoding="utf-8",
    )
    now = datetime.now().astimezone()
    yesterday = {"sourceTime": (now - timedelta(days=1)).replace(hour=7, minute=0, second=0, microsecond=0).isoformat()}
    token = f"r{int(time.time())}"

    job = _api(leg, f"""return await api.createCronJob({{
        deliver: 'local', name: 'Morning brief {token}', no_agent: true, prompt: '',
        schedule: '0 7 * * *', script: '{SCRIPT}',
        freshness: {{ cutoff: 'same_day', action: 'warn' }} }})""")
    job_id, profile = job["id"], job.get("profile") or "default"
    leg.record("created_rule", job.get("freshness"))

    _declare(leg, yesterday)
    _run(leg, job_id)
    _declare(leg, None)
    _run(leg, job_id)
    _declare(leg, {"sourceTime": datetime.now().astimezone().isoformat()})
    _run(leg, job_id)
    switched = _api(leg, f"""try {{
        const j = await api.updateCronJob({json.dumps(job_id)}, {{ freshness: {{ cutoff: 'same_day', action: 'hold' }} }});
        return JSON.stringify(j.freshness ?? null) }} catch (e) {{ return 'refused: ' + String(e).slice(0, 120) }}""")
    leg.record("switch_to_hold", switched)
    _declare(leg, yesterday)
    _run(leg, job_id)

    leg.eval(f"""(async () => {{ const s = await import('/src/app/routines/routines-store.ts');
        s.selectRoutine({{ id: {json.dumps(job_id)}, profile: {json.dumps(profile)} }}); return true }})()""")
    leg.goto("/cron")
    leg.wait_for(f"{ROWS}.length >= 4", 60, "four runs in the run history")
    time.sleep(1.5)
    leg.record("outcomes", "|".join(leg.eval(OUTCOMES)[:4]))
    leg.record("ledger", _ledger(leg, job_id))
    leg.eval(f"{ROWS}[0].scrollIntoView({{block: 'center'}})")
    leg.shot("run-history")

    marks = leg.eval("document.querySelectorAll('.routines-runs-freshness').length")
    leg.record("marks", marks)
    if marks:
        point = leg.eval("""(() => { const r = document.querySelector('.routines-runs-freshness[data-freshness="stale"]')
            .getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] })()""")
        for dx in (-3, 0):  # a move onto the mark, as a pointer arriving
            leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=point[0] + dx, y=point[1])
        leg.wait_for("!!document.querySelector('[data-slot=\"tooltip-content\"], [role=tooltip]')", 10, "the source tooltip")
        time.sleep(0.6)
        leg.record("tooltip", leg.eval("""(document.querySelector('[data-slot="tooltip-content"]')
            || document.querySelector('[role=tooltip]')).innerText.trim()"""))
        leg.shot("source-tooltip")
        leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=5, y=5)

    leg.click("Edit routine")
    summary = "[role=dialog] .routines-advanced-disclosure > summary"
    leg.wait_for(f"!!document.querySelector('{summary}')", 20, "the sheet's Advanced section")
    time.sleep(0.8)  # the sheet slides in
    leg.click(selector=summary)
    leg.wait_for("document.querySelector('[role=dialog] .routines-advanced-disclosure').open", 10, "Advanced open")
    time.sleep(0.5)
    has_field = bool(leg.eval("!!document.querySelector('#routine-freshness')"))
    leg.record("sheet_has_freshness", has_field)
    if has_field:
        leg.record("sheet_value", leg.eval("document.querySelector('#routine-freshness').innerText.trim()"))
        leg.eval("document.querySelector('#routine-freshness').scrollIntoView({block: 'center'})")
    leg.shot("sheet-advanced")
    if has_field:
        leg.click(selector="#routine-freshness")
        leg.wait_for("document.querySelectorAll('[role=option]').length > 0", 10, "the freshness choices")
        leg.record("choices", "|".join(leg.eval("[...document.querySelectorAll('[role=option]')].map(o => o.innerText.trim())")))
        leg.shot("freshness-choices")
        for kind in ("keyDown", "keyUp"):
            leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
