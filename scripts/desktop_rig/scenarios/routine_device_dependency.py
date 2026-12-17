"""A routine that needs a computer that is not connected (TIME-051).

Creates, through the leg's own backend, a routine with ``requires_device`` naming a computer that never
connected (``laptop-rig00001``) plus a server-only twin, opens the dependent one in Routines and shoots
its "Where it runs" card before any check. Then Run now: the backend's pre-fire device gate refuses the
run (blocked, never moved to another machine), stamps ``device_probe``, and the card shows the check's
time with "Never seen connected". The twin runs past the gate (its status is anything but the
device refusal). Records, read back from the backend:

    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_device_dependency.py \\
        --expect "head.card=true" --expect "head.probe_connected=false" --expect "head.blocked=true" \\
        --expect "head.twin_blocked=false"

The rig's agent runs on this same computer, so "Needs this computer" (offered only for an agent on
another machine) and its unattended warning are not on screen here; routine-device.test.tsx covers them.
"""

import json
import time

MAKE = """(async () => { const api = await import('/src/hermes.ts');
  const base = { deliver: 'local', prompt: 'Tidy the Downloads folder on my laptop', schedule: 'every 1d' };
  const dep = await api.createCronJob({ ...base, name: %(dep)s, requires_device: 'laptop-rig00001' });
  const twin = await api.createCronJob({ ...base, name: %(twin)s });
  return { dep: dep.id, twin: twin.id, profile: dep.profile || null } })()"""

JOB = """(async () => { const api = await import('/src/hermes.ts');
  const job = (await api.getCronJobs('all')).find(j => j.id === %s);
  return job ? { requires_device: job.requires_device ?? null, probe: job.device_probe ?? null,
    last_status: job.last_status ?? null, last_error: job.last_error ?? null } : null })()"""

RUN = """(async () => { const api = await import('/src/hermes.ts'); await api.triggerCronJob(%s); return true })()"""

CARD = "!!document.querySelector('[data-slot=routine-device]')"
PROBE = "(document.querySelector('[data-slot=routine-device-probe]') || {}).innerText || ''"


def blocked(job) -> bool:
    return bool(job and "needs laptop-rig00001" in (job.get("last_error") or ""))


def run(leg) -> None:
    stamp = int(time.time())
    names = {"dep": json.dumps(f"Tidy laptop r{stamp}"), "twin": json.dumps(f"Server digest r{stamp}")}
    leg.goto("/cron")
    leg.dismiss_first_run()
    time.sleep(2)
    made = leg.eval(MAKE % names)
    leg.record("requires_device", leg.eval(JOB % json.dumps(made["dep"]))["requires_device"] or "")

    leg.goto("/cron")
    time.sleep(2)
    leg.click(f"Tidy laptop r{stamp}", timeout=40)
    leg.wait_for(CARD, 30, "the Where it runs card")
    leg.record("card", "true")
    leg.record("probe_before", leg.eval(PROBE))
    leg.shot("needs-device")

    leg.eval(RUN % json.dumps(made["dep"]))
    leg.eval(RUN % json.dumps(made["twin"]))
    leg.wait_for(f"{JOB % json.dumps(made['dep'])}.then(j => !!(j && j.probe && j.probe.checked_at))", 90, "the device check")
    dep = leg.eval(JOB % json.dumps(made["dep"]))
    leg.record("probe_connected", str(bool(dep["probe"].get("connected"))).lower())
    leg.record("blocked", str(blocked(dep)).lower())
    leg.wait_for(f"{JOB % json.dumps(made['twin'])}.then(j => !!(j && j.last_status))", 120, "the twin's run")
    twin = leg.eval(JOB % json.dumps(made["twin"]))
    leg.record("twin_status", twin["last_status"] or "")
    leg.record("twin_blocked", str(blocked(twin)).lower())

    leg.goto("/cron")  # re-read the list: the runs were started outside the page
    time.sleep(2)
    leg.click(f"Tidy laptop r{stamp}", timeout=40)
    leg.wait_for(f"({PROBE}).startsWith('Not connected')", 60, "the card's check line")
    leg.record("probe_after", leg.eval(PROBE))
    leg.shot("checked")
