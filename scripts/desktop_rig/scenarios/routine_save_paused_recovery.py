"""A paused save whose response is lost after the backend committed it (TIME-016 failure path).

Needs a run prepared so that each leg serves a second agent ``ops`` and its backend drops the
first create response right after the commit: a rig-only plugin wraps the router's
``_create_cron_job_sync(*args, **kwargs)`` and exits after storing a ``…dropcommit…`` job.
Persist a marker per name before exiting so the restarted backend serves the retry normally.
The app sees a reset connection and re-ensures its gateway by itself.

Per leg: New routine for agent ``ops``, Blank, Custom ``* * * * *`` (due within the minute), then
Save paused when the footer has it (head) or Create routine (main). Records the error the sheet
kept, the one stored copy, and, after waiting past the due minute with the ticker alive, whether
the routine fired. Retries Save paused in that same sheet, then reloads and reopens it under its
agent, and on a staged leg presses Resume and waits for its first real fire::

    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_save_paused_recovery.py \\
        --expect "head.copies=1" --expect "head.fired_before_resume=false" --expect "head.retry_same_id=true" \\
        --expect "head.reopened_same_id=true" --expect "head.fired_after_resume=true" \\
        --expect "main.fired_before_resume=true"
"""

import importlib.util
import json
import math
import time
from pathlib import Path

_spec = importlib.util.spec_from_file_location("routine_save_paused", Path(__file__).with_name("routine_save_paused.py"))
assert _spec and _spec.loader
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

AGENT = "ops"

JOBS = """(async () => { const api = await import('/src/hermes.ts');
  try { const jobs = await api.getCronJobs('all');
    return jobs.filter(j => (j.name || '').includes(%s)).map(j => ({ id: j.id, profile: j.profile, state: j.state,
      enabled: j.enabled, next_run_at: j.next_run_at ?? null, last_run_at: j.last_run_at ?? null,
      pending_slot: j.pending_slot ?? null, heartbeat: j.scheduler_heartbeat_age_s ?? null })) }
  catch (e) { return null } })()"""

RUNS = """(async () => { const api = await import('/src/api/cron.ts');
  try { return (await api.getCronJobRuns(%s, 20, { profile: %s })).length } catch (e) { return -1 } })()"""

TOASTS = """(() => [...document.querySelectorAll('[data-sonner-toast], [role=alert], [role=status]')]
  .filter(e => e.getBoundingClientRect().width > 0).map(e => e.innerText.trim()).filter(Boolean).join(' | '))()"""


def caption(leg, text: str) -> None:
    """A labelled rig caption (not app UI) so a recording says what the wait is."""
    leg.eval(f"""(() => {{ let d = document.getElementById('rig-caption');
      if (!d) {{ d = document.createElement('div'); d.id = 'rig-caption';
        d.style.cssText = 'position:fixed;left:50%;top:10px;transform:translateX(-50%);z-index:2147483647;'
          + 'background:#111827;color:#f9fafb;font:600 13px system-ui;padding:6px 12px;border-radius:6px;'
          + 'border:2px solid #f59e0b;pointer-events:none'; document.body.appendChild(d) }}
      d.textContent = {json.dumps(text)}; d.style.display = {json.dumps('block' if text else 'none')} }})()""")


def jobs(leg, token: str):
    return leg.eval(JOBS % json.dumps(token))


def pick_option(leg, trigger: str, label: str) -> None:
    leg.click(selector=trigger)
    find = f"""[...document.querySelectorAll('[role=option]')].find(e => e.innerText.trim().toLowerCase() === {json.dumps(label.lower())})"""
    leg.wait_for(f"!!{find}", 20, f"option {label}")
    leg.eval(f"{find}.setAttribute('data-rig-pick', '')")
    leg.click(selector="[data-rig-pick]")
    leg.eval("document.querySelectorAll('[data-rig-pick]').forEach(e => e.removeAttribute('data-rig-pick'))")


def wait_until(leg, deadline: float, what: str, done=None) -> object:
    """Poll until *done()* is truthy or the wall clock passes *deadline*; marks the wait for recorders."""
    leg.waiting = True
    try:
        while time.time() < deadline:
            value = done() if done else None
            if value:
                return value
            caption(leg, f"Rig: {what} (real time, {max(0, int(deadline - time.time()))} s left)")
            time.sleep(2)
        return done() if done else None
    finally:
        leg.waiting = False
        caption(leg, "")


def verify_retry(leg, token: str, original_id: str) -> None:
    stored = jobs(leg, token) or []
    leg.record("copies_after_retry", len(stored))
    same = len(stored) == 1 and stored[0]["id"] == original_id and stored[0]["profile"] == AGENT
    leg.record("retry_same_id", str(same).lower())
    if not same or stored[0]["state"] != "paused" or stored[0]["enabled"] or stored[0]["next_run_at"] is not None:
        raise AssertionError(f"expected only the original paused {AGENT} routine after retry: {stored}")
    leg.shot("retried")


def reload_window(leg) -> None:
    leg.eval("window.__rigReload = 1; location.reload()")
    gone = "(() => { try { return !window.__rigReload } catch (e) { return false } })()"
    leg.wait_for(gone, 60, "the reloaded window")
    leg.assert_redesign_shell(timeout=120)
    leg.dismiss_first_run()
    time.sleep(4)


def run(leg) -> None:
    token = f"Inbox sweep dropcommit r{int(time.time())}"
    leg.goto("/cron")
    leg.dismiss_first_run()
    base_open(leg)
    pick_option(leg, "#routine-agent", AGENT)
    base.type_into(leg, "#routine-name", token)
    base.type_into(leg, "#routine-instruction", "Summarize anything new in my inbox")
    pick_option(leg, "#routine-frequency [role=combobox]", "Custom")
    base.type_into(leg, '#routine-frequency input[aria-label="Custom"]', "* * * * *")
    time.sleep(0.8)
    buttons = leg.eval(base.BUTTONS)
    leg.record("footer_buttons", ",".join(buttons))
    staged = "Save paused" in buttons

    # Commit well inside a minute, so the next whole minute is the due boundary.
    while not 3 <= time.localtime().tm_sec <= 30:
        time.sleep(0.5)
    leg.shot("filled")
    clicked = time.time()
    due = math.ceil((clicked + 1) / 60) * 60
    leg.record("due_at", time.strftime("%H:%M:%S", time.localtime(due)))
    leg.click("Save paused" if staged else "Create routine")

    # The response is lost: the sheet must stay open with its error and draft.
    leg.wait_for(f"{TOASTS}.length > 0", 60, "the save error")
    time.sleep(1.0)
    leg.record("sheet_kept", bool(leg.eval("!!document.querySelector('[role=dialog]')")))
    leg.record("error_toast", leg.eval(TOASTS))
    leg.record("draft_kept", leg.eval(f"document.getElementById('routine-name')?.value === {json.dumps(token)}"))
    leg.shot("lost-response")

    # The backend did commit: exactly one copy, in its agent, under the paused/armed state chosen.
    stored = wait_until(leg, time.time() + 90, "backend restarting after the lost response",
                        lambda: (jobs(leg, token) or None))
    if not isinstance(stored, list) or not stored:
        raise AssertionError("the committed routine never listed")
    leg.record("copies", len(stored))
    job = stored[0]
    leg.record("job_id", job["id"])
    leg.record("profile", job["profile"])
    leg.record("committed_state", job["state"])
    leg.record("committed_armed", str(bool(job["enabled"]) and job["next_run_at"] is not None).lower())

    # Cross the due minute plus a full tick with the scheduler alive, then read what happened.
    def fired():
        stored_now = jobs(leg, token)
        return stored_now and stored_now[0]["last_run_at"]

    wait_until(leg, due + 100, f"waiting past the due minute {time.strftime('%H:%M', time.localtime(due))}", fired)
    after = jobs(leg, token)[0]
    leg.record("fired_before_resume", str(bool(after["last_run_at"])).lower())
    leg.record("claim_before_resume", str(after["pending_slot"] is not None).lower())
    leg.record("runs_before_resume", leg.eval(RUNS % (json.dumps(job["id"]), json.dumps(job["profile"]))))
    leg.record("ticker_heartbeat_age_s", after["heartbeat"])

    # Retry the actual failed submission before refreshing. Main has only an armed create.
    leg.click("Save paused" if staged else "Cancel")
    leg.wait_for("!document.querySelector('[role=dialog]')", 60, "the sheet to close")
    if staged:
        verify_retry(leg, token, job["id"])
    reload_window(leg)
    leg.goto("/cron")
    leg.dismiss_first_run()
    time.sleep(2)
    if not leg.eval(f"document.body.innerText.includes({json.dumps(token)})"):
        leg.click("Routines", timeout=30)
    leg.wait_text(token, 60)
    # The list row: its own card (the smallest clickable holding the name), tagged with its agent.
    row = leg.eval(f"""(() => {{ const rows = [...document.querySelectorAll('button, a, [role=button]')]
      .filter(e => e.getBoundingClientRect().width > 0 && e.innerText.includes({json.dumps(token)}));
      const row = rows.find(e => !rows.some(o => o !== e && e.contains(o)));
      if (!row) return null; row.setAttribute('data-rig-row', ''); return row.innerText.trim() }})()""")
    leg.record("list_row", (row or "").replace("\n", " | "))
    leg.record("list_row_agent", str(AGENT.lower() in (row or "").lower().split("\n")[-1].lower()).lower())
    leg.shot("listed")
    leg.click(selector="[data-rig-row]", timeout=30)
    leg.wait_for("""[...document.querySelectorAll('button[aria-label]')].some(e => e.getBoundingClientRect().width > 0
      && /^(Resume|Pause)/.test(e.getAttribute('aria-label')))""", 30, "the routine detail")
    time.sleep(1.0)
    leg.record("reopened_route", leg.eval("location.hash"))
    # Same routine: the detail shows its name, the route or the store names its id, and no second copy.
    now_stored = jobs(leg, token) or []
    same = (len(now_stored) == 1 and now_stored[0]["id"] == job["id"]
            and bool(leg.eval(f"!!document.querySelector('section[aria-label={json.dumps(token)}]')")))
    leg.record("reopened_same_id", str(same).lower())
    toggle = leg.eval("""(() => { const b = [...document.querySelectorAll('button[aria-label]')]
      .filter(e => e.getBoundingClientRect().width > 0)
      .find(e => /^(Resume|Pause)/.test(e.getAttribute('aria-label'))); return b ? b.getAttribute('aria-label') : '' })()""")
    leg.record("detail_toggle", toggle)
    leg.shot("reopened")
    if not staged:
        return

    # Arming is the user's explicit step; the next minute is then its first real fire.
    leg.click(selector=f'button[aria-label="{toggle}"]')
    leg.wait_for(f"({JOBS % json.dumps(token)}).then(js => js && js[0].enabled && !!js[0].next_run_at)", 30, "armed")
    armed = jobs(leg, token)[0]
    leg.record("resumed_state", armed["state"])
    leg.record("resumed_next_run_at", armed["next_run_at"])
    leg.record("copies_after_resume", len(jobs(leg, token)))
    nxt = math.ceil((time.time() + 1) / 60) * 60
    wait_until(leg, nxt + 100, f"armed: waiting for its first fire at {time.strftime('%H:%M', time.localtime(nxt))}", fired)
    leg.record("fired_after_resume", str(bool(jobs(leg, token)[0]["last_run_at"])).lower())
    leg.wait_for(f"{TOASTS}.length === 0", 30, "toasts to clear")
    leg.shot("resumed")


def base_open(leg) -> None:
    """Routines → New routine → Blank (the same steps as routine_save_paused)."""
    new_routine = """[...document.querySelectorAll('button')].some(e => e.getBoundingClientRect().width > 0
      && (e.innerText || e.getAttribute('aria-label') || '').trim() === 'New routine')"""
    time.sleep(2)
    if not leg.eval(new_routine):
        leg.click("Routines", timeout=30)
    leg.wait_for(new_routine, 60, "New routine")
    time.sleep(2)
    for _ in range(3):
        leg.click("New routine", timeout=40)
        try:
            leg.wait_for("!!document.querySelector('[role=dialog]')", 10, "sheet")
            break
        except TimeoutError:
            continue
    leg.wait_text("Create your own routine", 20)
    leg.eval("""(() => { const r = document.querySelector('[role=dialog] input[type=radio], [role=dialog] [role=radio]');
      (r.closest('label') || r).setAttribute('data-rig-blank', ''); return true })()""")
    leg.click(selector="[data-rig-blank]")
    leg.wait_for("!!document.getElementById('routine-instruction')", 20, "the routine fields")
