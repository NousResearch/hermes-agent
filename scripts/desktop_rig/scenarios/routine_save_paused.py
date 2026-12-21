"""A new routine saved paused from the Routines sheet (TIME-016).

Opens Routines → New routine, starts Blank, names it with a per-run token, sets Every day, and
shoots the filled sheet. A leg whose footer offers "Save paused" saves through it; a leg without
one (main) saves through "Create routine". Records the footer's buttons and, read back from the
leg's own backend, the stored job's ``state``/``enabled``/``next_run_at``:

    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_save_paused.py \\
        --expect "head.saved_state=paused" --expect "head.armed=false" --expect "head.detail_toggle=Resume"
"""

import json
import time

BUTTONS = """(() => [...document.querySelectorAll('[data-sheet-footer] button')]
  .filter(e => e.getBoundingClientRect().width > 0).map(e => e.innerText.trim()).filter(Boolean))()"""

JOB = """(async () => { const api = await import('/src/hermes.ts');
  const jobs = await api.getCronJobs('all');
  const job = jobs.find(j => (j.name || '').includes(%s));
  return job ? { state: job.state, enabled: job.enabled, next_run_at: job.next_run_at ?? null, profile: job.profile } : null })()"""


def type_into(leg, selector: str, text: str) -> None:
    leg.click(selector=selector)
    leg.cdp("Input.insertText", text=text)


def run(leg) -> None:
    token = f"Inbox sweep r{int(time.time())}"
    leg.goto("/cron")
    leg.dismiss_first_run()
    new_routine = """[...document.querySelectorAll('button')].some(e => e.getBoundingClientRect().width > 0
      && (e.innerText || e.getAttribute('aria-label') || '').trim() === 'New routine')"""
    time.sleep(2)
    if not leg.eval(new_routine):  # a narrow window lands on the last routine: its breadcrumb goes back
        leg.click("Routines", timeout=30)
    leg.wait_for(new_routine, 60, "New routine")
    time.sleep(2)  # the page's first paint can land under the boot splash, which eats a click
    for _ in range(3):
        leg.click("New routine", timeout=40)
        try:
            leg.wait_for("!!document.querySelector('[role=dialog]')", 10, "sheet")
            break
        except TimeoutError:
            continue
    leg.wait_text("Create your own routine", 20)
    # Blank: the first "Start from" card (a native radio inside its label).
    leg.eval("""(() => { const r = document.querySelector('[role=dialog] input[type=radio], [role=dialog] [role=radio]');
      (r.closest('label') || r).setAttribute('data-rig-blank', ''); return true })()""")
    leg.click(selector="[data-rig-blank]")
    leg.wait_for("!!document.getElementById('routine-instruction')", 20, "the routine fields")
    type_into(leg, "#routine-name", token)
    type_into(leg, "#routine-instruction", "Summarize anything new in my inbox")
    leg.click(selector='#routine-frequency [role=combobox]')
    leg.wait_for("[...document.querySelectorAll('[role=option]')].some(e => e.innerText.trim() === 'Every day')", 20, "options")
    leg.eval("""[...document.querySelectorAll('[role=option]')].find(e => e.innerText.trim() === 'Every day')
      .setAttribute('data-rig-daily', '')""")
    leg.click(selector="[data-rig-daily]")
    leg.wait_text("Every day at", 20)
    time.sleep(0.8)
    buttons = leg.eval(BUTTONS)
    leg.record("footer_buttons", ",".join(buttons))
    leg.shot("sheet")

    staged = "Save paused" in buttons
    leg.click("Save paused" if staged else "Create routine")
    leg.wait_for("!document.querySelector('[role=dialog]')", 30, "the sheet to close")
    leg.wait_for(f"{JOB % json.dumps(token)}.then(j => !!j)", 30, "the saved routine")
    job = leg.eval(JOB % json.dumps(token))
    leg.record("saved_state", job["state"])
    leg.record("armed", str(bool(job["enabled"]) and job["next_run_at"] is not None).lower())
    leg.record("next_run_at", job["next_run_at"] or "")
    time.sleep(1.5)
    toggle = leg.eval("""(() => { const b = [...document.querySelectorAll('button[aria-label]')]
      .filter(e => e.getBoundingClientRect().width > 0)
      .find(e => /^(Resume|Pause)/.test(e.getAttribute('aria-label'))); return b ? b.getAttribute('aria-label') : '' })()""")
    leg.record("detail_toggle", toggle)
    leg.shot("saved")
    if staged:
        # Arming is the user's explicit step: Resume on the page Save paused opened.
        leg.click(selector=f'button[aria-label="{toggle}"]')
        leg.wait_for(f"{JOB % json.dumps(token)}.then(j => j && j.enabled && !!j.next_run_at)", 30, "the routine armed")
        job = leg.eval(JOB % json.dumps(token))
        leg.record("resumed_state", job["state"])
        time.sleep(1.0)
        leg.shot("resumed")
