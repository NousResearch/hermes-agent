"""A routine's time zone and pause across machines, recorded as one continuous take per leg.

Needs two saved machines: ``old`` (a Hermes from before per-routine zones) and ``other`` (current)::

    just desktop-rig up --leg main=<before> --leg head=<after> \\
        --machine old=c70876b9fe8f1~1 --machine other=HEAD
    just desktop-rig shoot --run "$run" scripts/desktop_rig/scenarios/routine_zone_machines.py

1. The window's clock is set to Paris (CDP timezone override); the agent's computer runs on its own
   host zone. A new "Every day 09:00" routine on the agent's zone shows when it first runs.
2. On ``old``, a routine pinned to New York is refused and nothing is left behind on that machine.
3. On ``other``, Pause is clicked while that machine's backend is stopped; the window switches to
   This device before the answer arrives. This device's list must not change, and ``other`` ends paused.
"""

import json
import os
import signal
import time
from pathlib import Path

def _recorder_class():
    """The continuous-capture helper, from this tree or the file ``RIG_RECORDER`` names (None: shots only)."""
    try:
        from scripts.desktop_rig.scenarios.rig_recorder import Recorder  # type: ignore[import-not-found]

        return Recorder
    except ImportError:
        path = os.environ.get("RIG_RECORDER")
        if not path:
            return None
        import importlib.util

        spec = importlib.util.spec_from_file_location("rig_recorder", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Recorder

from scripts.desktop_rig.scenarios.routine_zone_pick import SHEET, _pick_option, _set_text, _set_time

VIEWER_ZONE = "Europe/Paris"
TOASTS = """[...document.querySelectorAll('[data-sonner-toast], [role="status"], [role="alert"]')]
  .map(e => e.innerText.trim()).filter(Boolean)"""


def _js(leg, body: str):
    return leg.eval(f"(async () => {{ {body} }})()")


def _open_blank_sheet(leg, name: str) -> None:
    leg.eval(
        "(() => { const d = document.querySelector('.routines-detail'); if (!d) return false;"
        " d.querySelector('nav button')?.click(); return true })()"
    )
    time.sleep(1)
    leg.wait_for("[...document.querySelectorAll('button')].some(b => b.innerText.trim() === 'New routine')", 30, "New routine")
    leg.click("New routine")
    leg.wait_for(f"!!{SHEET}", 15, "the routine sheet")
    leg.click(selector='[role="dialog"] label.routines-tile')
    time.sleep(0.6)
    _set_text(leg, "#routine-name", name)
    _set_text(leg, "#routine-instruction", "Collect what the team shipped yesterday")
    _pick_option(leg, '[role="dialog"] [aria-label="Frequency"]', "Every day")
    _set_time(leg, "09:00")
    time.sleep(1.5)  # the agent's clock arrives from its gateway


def _close_sheet(leg) -> None:
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.wait_for(f"!{SHEET}", 15, "the sheet to close")
    time.sleep(0.8)


def _machine_pid(leg, label: str) -> int:
    state = json.loads((Path(leg.out_dir).parent / "state.json").read_text(encoding="utf-8-sig"))
    machine = next(m for m in state["machines"] if m["label"] == label)
    name = f"{leg.name}-{machine['id']}-serve"
    return next(p["pid"] for p in state["procs"] if p["name"] == name)


def _seed_same_id_locally(leg, job_id: str) -> bool:
    """Copy `other`'s stored routine into This device's own jobs.json under the same id: two real
    routines, one per machine, whose rows share a key in the window's list."""
    run_dir = Path(leg.out_dir).parent
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8-sig"))
    other = next(m for m in state["machines"] if m["label"] == "other")
    legs = run_dir / "legs" / leg.name
    source = next((legs / "machines" / other["id"]).rglob("cron/jobs.json"))
    targets = [p for p in legs.rglob("cron/jobs.json") if "machines" not in p.relative_to(legs).parts]
    target = targets[0] if targets else legs / "home" / ".hermes" / "cron" / "jobs.json"
    entry = next(j for j in json.loads(source.read_text(encoding="utf-8-sig"))["jobs"] if j["id"] == job_id)
    doc = json.loads(target.read_text(encoding="utf-8-sig")) if target.exists() else {"jobs": []}
    doc["jobs"] = [j for j in doc["jobs"] if j["id"] != job_id] + [{**entry, "name": entry["name"] + " (this device)"}]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return True


def _jobs_named(leg, needle: str) -> list:
    return _js(
        leg,
        "const api = await import('/src/hermes.ts'); const jobs = await api.getCronJobs('all');"
        f" return jobs.filter(j => (j.name ?? '').includes({json.dumps(needle)})).map(j => ({{ id: j.id, enabled: j.enabled }}))",
    )


def _local_rows(leg) -> list:
    return _js(
        leg,
        "const s = await import('/src/store/cron.ts');"
        " return s.$cronJobs.get().map(j => ({ id: j.id, name: j.name, enabled: j.enabled }))"
        ".concat([{ awaiting: [...s.$cronJobsAwaitingRefresh.get()].length }])",
    )


def run(leg):
    token = f"m{int(time.time())}"
    recorder_cls = _recorder_class()
    recorder = recorder_cls(leg, "video") if recorder_cls else None
    try:
        leg.cdp("Emulation.setTimezoneOverride", timezoneId=VIEWER_ZONE)
        leg.goto("/cron")
        leg.dismiss_first_run()
        leg.assert_redesign_shell(timeout=120)
        time.sleep(2)
        leg.record("viewer_zone", leg.eval("Intl.DateTimeFormat().resolvedOptions().timeZone"))
        leg.record("agent_clock", _js(leg, "const api = await import('/src/hermes.ts');"
                                         " return api.getOwnerCronClock ? await api.getOwnerCronClock({}) : 'no route'"))

        # 1. The agent's own zone, previewed on the agent's clock.
        _open_blank_sheet(leg, f"Standup {token}")
        leg.record("first_run_line", leg.eval("document.querySelector('.routines-first-run')?.innerText ?? null"))
        leg.record("zone_preview", leg.eval("document.querySelector('[data-slot=\"routine-zone-preview\"]')?.innerText ?? null"))
        leg.eval("document.querySelector('[data-sheet-scroll]')?.scrollTo({ top: 1e6 })")
        time.sleep(0.8)
        leg.shot("inherited-zone-preview")
        time.sleep(2)
        _close_sheet(leg)

        # 2. A machine that predates per-routine zones refuses a pinned zone, leaving nothing behind.
        leg.switch_machine("old")
        leg.goto("/cron")
        time.sleep(2)
        old_name = f"NY standup {token}"
        _open_blank_sheet(leg, old_name)
        _pick_option(leg, "#routine-timezone", "America/New York")
        leg.click(selector='[role="dialog"] button[type="submit"]')
        time.sleep(4)
        leg.record("old_sheet_open", bool(leg.eval(f"!!{SHEET}")))
        leg.record("old_error", leg.eval(
            "(() => { const d = document.querySelector('[role=\"dialog\"]'); if (!d) return null;"
            " return [...d.querySelectorAll('[role=\"alert\"], .text-destructive, [data-slot=\"field-error\"]')]"
            ".map(e => e.innerText.trim()).filter(Boolean).join(' | ') || null })()"))
        leg.record("old_toasts", leg.eval(TOASTS))
        leg.record("old_jobs_left", _jobs_named(leg, old_name))
        leg.shot("old-machine-refused")
        if leg.eval(f"!!{SHEET}"):
            _close_sheet(leg)

        # 3. Pause in flight on `other`, window switched to This device before the answer.
        leg.switch_machine("other")
        leg.goto("/cron")
        time.sleep(2)
        # `other` may run on a clock that names no zone (DESKTOP_RIG_MACHINE_TZ, e.g. NPT-5:45).
        leg.record("other_clock", _js(leg, "const api = await import('/src/hermes.ts');"
                                         " return api.getOwnerCronClock ? await api.getOwnerCronClock({}) : 'no route'"))
        _open_blank_sheet(leg, f"Offset standup {token}")
        leg.record("other_first_run_line", leg.eval("document.querySelector('.routines-first-run')?.innerText ?? null"))
        leg.record("other_zone_preview", leg.eval("document.querySelector('[data-slot=\"routine-zone-preview\"]')?.innerText ?? null"))
        leg.eval("document.querySelector('[data-sheet-scroll]')?.scrollTo({ top: 1e6 })")
        time.sleep(0.8)
        leg.shot("offset-zone-preview")
        time.sleep(1.5)
        _close_sheet(leg)
        name = f"Brief {token}"
        created = _js(
            leg,
            "const api = await import('/src/hermes.ts');"
            f" const job = await api.createCronJob({{ name: {json.dumps(name)}, prompt: 'Summarize my day',"
            " schedule: '0 9 * * *', deliver: 'local' });"
            " const actions = await import('/src/app/cron/cron-actions.ts');"
            " await actions.refreshCronJobs('all'); return job.id",
        )
        leg.record("same_id_seeded", _seed_same_id_locally(leg, created))
        leg.wait_for(f"document.body.innerText.includes({json.dumps(name)})", 30, "the routine in the list")
        leg.eval(
            "(() => { const row = [...document.querySelectorAll('.routines-row')]"
            f".find(r => r.innerText.includes({json.dumps(name)})); row.click(); return true }})()"
        )
        leg.wait_for("!!document.querySelector('.routines-detail')", 20, "the routine's page")
        time.sleep(1.5)
        leg.shot("other-before-pause")
        pid = _machine_pid(leg, "other")
        os.kill(pid, signal.SIGSTOP)
        try:
            leg.eval(
                "(() => { const b = [...document.querySelectorAll('.routines-detail button[aria-label]')]"
                ".find(x => /^pause/i.test(x.getAttribute('aria-label'))); b.click(); return !!b })()"
            )
            time.sleep(1)
            leg.switch_machine(None)
            leg.goto("/cron")
            time.sleep(2)
            local_before = _local_rows(leg)
        finally:
            os.kill(pid, signal.SIGCONT)
        time.sleep(5)
        local_after = _local_rows(leg)
        leg.record("local_same_id_enabled", _js(
            leg, f"const api = await import('/src/hermes.ts'); return (await api.getCronJob({json.dumps(created)})).enabled"))
        leg.record("local_rows_before_answer", local_before)
        leg.record("local_rows_after_answer", local_after)
        leg.record("local_unchanged", local_before == local_after)
        leg.shot("this-device-after-answer")

        leg.switch_machine("other")
        leg.goto("/cron")
        time.sleep(2)
        leg.record("other_backend_enabled", _js(
            leg, f"const api = await import('/src/hermes.ts'); return (await api.getCronJob({json.dumps(created)})).enabled"))
        leg.eval(
            "(() => { const row = [...document.querySelectorAll('.routines-row')]"
            f".find(r => r.innerText.includes({json.dumps(name)})); row?.click(); return !!row }})()"
        )
        time.sleep(2)
        leg.record("other_chip", leg.eval("document.querySelector('.routines-detail .status-label')?.innerText.trim() ?? null"))
        leg.shot("other-after-switch-back")
        time.sleep(1.5)
    finally:
        if recorder:
            leg.record("video_frames", recorder.stop())
