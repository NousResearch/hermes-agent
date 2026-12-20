"""Routines: choose the machine a routine runs on (Run on), its checks, and a paused copy.

Needs a second machine: ``up ... --machine "Cloud box=HEAD"``. Both rig homes start alike, so the
scenario stages the gaps a real second machine has, in the rig's own scratch homes: this device gets
a second provider ("studio-llm", the rig's fake endpoint) the machine never had, and the machine's
copy of the Weekly review template's skill is moved aside. Records what each home's
``cron/jobs.json`` holds after each step:

    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_run_on.py \\
        --expect "head.run_on_offered=True" --expect "head.create_blocked_by_gap=True" \\
        --expect "head.save_paused_blocked_by_gap=True" --expect "head.machine_new_after_create=1" \\
        --expect "head.copy_paused=True" --expect "head.original_unchanged=True" \\
        --expect "main.run_on_offered=False"

The paused copy goes through the paused-creation route (draft id + target fence), so ``copy_paused``
also reads the machine's ``next_run_at``: a paused copy is never scheduled.
"""

import json
import time
from pathlib import Path

MACHINE = "Cloud box"
TEMPLATE = "Weekly review"
SKILL = ("productivity", "weekly-review-planning")
STUDIO_PROVIDER = """providers:
  studio-llm:
    name: Studio LLM
    base_url: {base_url}
    api_key: fake
"""
SHEET = '[role="dialog"]'


def _jobs(home: Path) -> list[dict]:
    path = home / ".hermes" / "cron" / "jobs.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return data.get("jobs", []) if isinstance(data, dict) else data


def _homes(leg) -> tuple[Path, Path]:
    leg_dir = leg.out_dir.parent / "legs" / leg.name
    machine = next((leg_dir / "machines").iterdir())
    return leg_dir / "home", machine / "home"


def _stage_gaps(local_home: Path, machine_home: Path) -> None:
    """This device has a provider and a skill the machine lacks (idempotent)."""
    config = local_home / ".hermes" / "config.yaml"
    text = config.read_text(encoding="utf-8-sig")
    if "studio-llm" not in text:
        base_url = next(line.split(":", 1)[1].strip() for line in text.splitlines() if "base_url:" in line)
        config.write_text(text.rstrip("\n") + "\n" + STUDIO_PROVIDER.format(base_url=base_url), encoding="utf-8")
    skill = machine_home / ".hermes" / "skills" / SKILL[0] / SKILL[1]
    if skill.exists():
        skill.rename(machine_home / ".hermes" / f"{SKILL[1]}.moved-aside")


def _pick_model(leg, model: str) -> None:
    """Advanced › Model: *model* as this device's signed-in providers list it."""
    leg.eval("document.querySelector('.routines-advanced-disclosure').open = true")
    leg.click(selector="#routine-model")
    leg.click(model)
    time.sleep(0.6)


def _button_disabled(leg, label: str) -> bool:
    return leg.eval(f"""(() => {{ const b = [...document.querySelectorAll('button')]
        .find(e => e.innerText.trim() === {json.dumps(label)} && e.getBoundingClientRect().width > 0);
        return b ? b.disabled : null }})()""")


def _new_routine(leg) -> None:
    leg.goto("/cron")
    # With a routine selected the page shows its detail; New routine opens the sheet by this store write.
    leg.eval("""(async () => { const s = await import('/src/app/routines/routines-store.ts');
        s.openRoutineSheet({ mode: 'create', profile: null }) })()""")
    leg.wait_for(f"!!document.querySelector('{SHEET}')", 20, "routine sheet")
    time.sleep(1.0)


def _pick_template(leg) -> None:
    leg.eval("document.querySelector('input[name=\"routine-start-from\"][value=\"template\"]').click()")
    finder = f"[...document.querySelectorAll('{SHEET} button')].find(e => e.innerText.includes({json.dumps(TEMPLATE)}))"
    leg.wait_for(f"!!{finder}", 30, "template list")
    leg.eval(f"{finder}.click()")
    leg.wait_for("!!document.getElementById('routine-instruction')", 20, "template fields")
    time.sleep(0.6)


def _choose_machine(leg, label: str) -> None:
    leg.click(selector="#routine-run-on")
    leg.click(label)
    time.sleep(0.8)


def _create(leg) -> None:
    leg.click("Create routine")
    leg.wait_for(f"!document.querySelector('{SHEET}')", 30, "sheet closed")
    time.sleep(1.0)


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    local_home, machine_home = _homes(leg)
    _stage_gaps(local_home, machine_home)

    # Counted as deltas: a rerun on the same rig finds the previous attempt's routines.
    local_ids = {job["id"] for job in _jobs(local_home)}
    machine_ids = {job["id"] for job in _jobs(machine_home)}

    # A routine on this machine first: the thing a later edit copies.
    _new_routine(leg)
    offered = leg.eval("!!document.getElementById('routine-run-on')")
    leg.record("run_on_offered", offered)
    leg.shot("01-new-routine-sheet")
    _pick_template(leg)
    leg.shot("02-template-here")
    _create(leg)
    mine = [job for job in _jobs(local_home) if job["id"] not in local_ids]
    leg.record("local_new_after_create", len(mine))
    if not offered:
        leg.record("machine_new_after_create", len([j for j in _jobs(machine_home) if j["id"] not in machine_ids]))
        return

    # A new routine on the other machine: its gap blocks Create until corrected.
    _new_routine(leg)
    _pick_template(leg)
    _pick_model(leg, "fake-model")
    leg.shot("03-model-picked-here")
    _choose_machine(leg, MACHINE)
    leg.wait_text(f"{MACHINE} doesn’t have", 30)
    leg.wait_text(f"isn’t set up on {MACHINE}", 10)
    leg.record("gap_text", leg.eval(
        "[...document.querySelectorAll('.routines-host-gaps li')].map(e => e.innerText.trim())"))
    leg.record("create_blocked_by_gap", _button_disabled(leg, "Create routine"))
    leg.record("save_paused_blocked_by_gap", _button_disabled(leg, "Save paused"))
    leg.shot("04-gaps-on-machine")
    leg.click("Use the agent’s model there")
    leg.record("create_blocked_after_model_fix", _button_disabled(leg, "Create routine"))
    leg.click("Run without them")
    leg.wait_for("""(() => { const b = [...document.querySelectorAll('button')]
        .find(e => e.innerText.trim() === 'Create routine'); return b && !b.disabled })()""", 20, "Create enabled")
    leg.record("create_blocked_after_fix", _button_disabled(leg, "Create routine"))
    leg.shot("05-corrected")
    _create(leg)
    leg.record("toast", leg.eval("""[...document.querySelectorAll('[data-sonner-toast], [role="status"]')]
        .map(e => e.innerText.trim()).filter(Boolean).slice(-1)[0] ?? null"""))
    leg.shot("06-created-elsewhere")
    remote = [job for job in _jobs(machine_home) if job["id"] not in machine_ids]
    leg.record("machine_new_after_create", len(remote))
    leg.record("machine_job_model", [(job.get("provider"), job.get("model")) for job in remote])
    leg.record("machine_job_skills", [job.get("skills") for job in remote])
    leg.record("machine_job_enabled", [job.get("enabled") for job in remote])
    machine_ids |= {job["id"] for job in remote}

    # Edit the local routine, choose the other machine: a separate paused copy there.
    before = _jobs(local_home)
    original = mine[0]
    leg.goto("/cron")
    leg.eval(f"""(async () => {{ const s = await import('/src/app/routines/routines-store.ts');
        s.selectRoutine({{ id: {json.dumps(original["id"])}, profile: 'default' }}) }})()""")
    leg.click("Edit routine", timeout=20)
    leg.wait_for(f"!!document.querySelector('{SHEET}')", 20, "edit sheet")
    _choose_machine(leg, MACHINE)
    leg.wait_text("Saving makes a separate, paused copy", 20)
    leg.wait_text(f"{MACHINE} doesn’t have", 30)
    leg.shot("07-copy-gap")
    leg.click("Run without them")
    leg.wait_for("""(() => { const b = [...document.querySelectorAll('button')]
        .find(e => e.innerText.trim() === 'Make paused copy'); return b && !b.disabled })()""", 20, "copy enabled")
    leg.shot("08-copy-ready")
    leg.click("Make paused copy")
    leg.wait_for(f"!document.querySelector('{SHEET}')", 30, "sheet closed")
    time.sleep(1.0)
    leg.shot("09-copied")
    copied = [job for job in _jobs(machine_home) if job["id"] not in machine_ids]
    leg.record("machine_new_after_copy", len(copied))
    leg.record("copy_paused", len(copied) == 1 and copied[0].get("enabled") is False
               and copied[0].get("state") == "paused" and copied[0].get("next_run_at") is None)
    leg.record("copy_prompt_matches", len(copied) == 1 and copied[0].get("prompt") == original.get("prompt"))
    after = _jobs(local_home)
    leg.record("original_unchanged", [(j["id"], j.get("enabled"), j.get("state")) for j in before]
               == [(j["id"], j.get("enabled"), j.get("state")) for j in after])
