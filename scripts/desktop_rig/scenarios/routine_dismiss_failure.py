"""Dismiss one failed routine on the Routines page, against real scheduled runs.

Three script routines on the leg's own gateway: "Weekly digest" fails once (Run now), "Price monitor"
fails every minute, "Inbox sweep" fails until its script is fixed. A leg without Dismiss (main) records
only the listing and that a later success clears on its own:

    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_dismiss_failure.py \\
        --expect "head.after_dismiss=Inbox sweep,Price monitor" --expect "head.after_reload=Inbox sweep,Price monitor" \\
        --expect "head.dismissed_monitor=Inbox sweep" --expect "head.next_failure=Inbox sweep,Price monitor" \\
        --expect "head.cleared_by_success=True" --expect "head.job_unchanged=True"
"""

import json
import time
from pathlib import Path

NAMES = ("Weekly digest", "Price monitor", "Inbox sweep")
JOBS = """(async () => (await (await import('/src/hermes.ts')).getCronJobs('all'))
  .map(j => ({ id: j.id, name: j.name, run: j.latest_execution?.id ?? '', status: j.latest_execution?.status ?? '' })))()"""
ATTENTION = """(() => { const h = [...document.querySelectorAll('h2')].find(e => e.innerText.trim() === 'Needs attention');
  return h ? [...h.closest('section').querySelectorAll('.routines-row-title')].map(e => e.innerText.trim()).sort().join(',') : '' })()"""
RAIL = """(() => { const b = [...document.querySelectorAll('[data-slot="global-nav"] button')]
  .find(e => (e.getAttribute('aria-label') || e.innerText).trim() === 'Routines'); return b?.getAttribute('aria-description') ?? '' })()"""


def _jobs(leg) -> dict:
    return {job["name"]: job for job in leg.eval(JOBS)}


def _wait_status(leg, name: str, status: str, after: str = "", timeout: float = 150) -> dict:
    """The routine's newest run once it is not *after* and ended with *status*, read from the backend."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = _jobs(leg)[name]
        if job["run"] != after and job["status"] == status:
            return job
        time.sleep(1)
    raise TimeoutError(f"[{leg.name}] {name}: no new {status} run")


def _wait_attention(leg, want: str, timeout: float = 40) -> str:
    leg.wait_for(f"{ATTENTION} === {json.dumps(want)}", timeout, f"Needs attention = {want}")
    return leg.eval(ATTENTION)


def _reload(leg) -> None:
    """Reload the window and come back to the list. Another process changing the host's network
    interfaces makes Chromium drop the module load, so a page that did not come up is reloaded again."""
    for _ in range(4):
        leg.eval("window.__rigOldPage = true")
        leg.cdp("Page.reload")
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            time.sleep(1)
            try:
                if leg.eval("!window.__rigOldPage && !!document.querySelector('[data-slot=\"global-nav\"]')"):
                    time.sleep(2)
                    leg.dismiss_first_run()
                    leg.goto("/cron")
                    leg.wait_text("Needs attention", 60)
                    return
            except RuntimeError:  # the old document's context is gone, the new one is not up yet
                continue
    raise TimeoutError(f"[{leg.name}] the window did not come back after a reload")


def _refresh(leg) -> None:
    """The page's own refresh key."""
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="r", code="KeyR", windowsVirtualKeyCode=82)


def run(leg) -> None:
    home = Path(leg.out_dir).parent / "legs" / leg.name / "home" / ".hermes"
    (home / "scripts").mkdir(exist_ok=True)
    for name in NAMES:
        slug = name.lower().replace(" ", "-")
        (home / "scripts" / f"{slug}.sh").write_text("echo 'The source did not answer' >&2\nexit 1\n", encoding="utf-8")
        every = "0 9 * * 0" if name == "Weekly digest" else "every 1m"
        leg.eval(f"""(async () => {{ const api = await import('/src/hermes.ts');
            for (const old of (await api.getCronJobs('all')).filter(j => j.name === {json.dumps(name)}))
              await api.deleteCronJob(old.id, {{ profile: old.profile }});
            await api.createCronJob({{ name: {json.dumps(name)}, prompt: '', schedule: {json.dumps(every)},
              script: {json.dumps(slug + '.sh')}, no_agent: true, deliver: 'local' }}, {{ profile: 'default' }}) }})()""")
    weekly = _jobs(leg)["Weekly digest"]["id"]
    leg.eval(f"import('/src/hermes.ts').then(api => api.triggerCronJob({json.dumps(weekly)}, {{ profile: 'default' }})).then(() => 1)")
    for name in NAMES:
        _wait_status(leg, name, "failed")
    leg.goto("/cron")
    leg.dismiss_first_run()
    _refresh(leg)
    leg.record("before", _wait_attention(leg, "Inbox sweep,Price monitor,Weekly digest"))
    leg.record("rail_before", leg.eval(RAIL))
    leg.shot("attention")
    has_dismiss = leg.eval("!!document.querySelector('button[aria-label^=\"Dismiss: \"]')")
    leg.record("has_dismiss", has_dismiss)

    if has_dismiss:
        stored = home / "cron" / "jobs.json"

        def record_of() -> dict:
            return next(j for j in json.loads(stored.read_text(encoding="utf-8-sig"))["jobs"] if j["id"] == weekly)

        before = record_of()
        leg.click(selector='button[aria-label="Dismiss: Weekly digest"]')
        leg.record("after_dismiss", _wait_attention(leg, "Inbox sweep,Price monitor"))
        leg.record("rail_after", leg.eval(RAIL))
        leg.shot("dismissed")
        leg.click(selector=f"[data-rig-row={leg.eval(_mark('Weekly digest'))}]")
        leg.wait_text("Runs", 20)
        time.sleep(2)
        leg.record("banner_after", leg.eval("!!document.querySelector('.routines-banner')"))
        leg.record("history", leg.eval("/failed/i.test(document.querySelector('.routines-runs-table')?.innerText ?? '')"))
        leg.shot("history")
        leg.click("Routines")
        _reload(leg)
        leg.record("after_reload", _wait_attention(leg, "Inbox sweep,Price monitor"))
        leg.record("job_unchanged", record_of() == before)

        # The page stays open: the next scheduled failure is a new run, so it shows again untouched.
        leg.click(selector=f"[data-rig-row={leg.eval(_mark('Price monitor'))}]")
        leg.wait_for("!!document.querySelector('.routines-banner')", 20, "the failed-run banner")
        time.sleep(1)
        leg.shot("banner")
        seen = _jobs(leg)["Price monitor"]["run"]
        leg.click("Dismiss")
        leg.click("Routines")
        leg.record("dismissed_monitor", _wait_attention(leg, "Inbox sweep", 10))
        _wait_status(leg, "Price monitor", "failed", after=seen)
        leg.record("next_failure", _wait_attention(leg, "Inbox sweep,Price monitor"))
        leg.shot("next-failure")

    # Fixed: the next scheduled run succeeds and clears by itself, with the page open and refreshed mid-run.
    seen = _jobs(leg)["Inbox sweep"]["run"]
    (home / "scripts" / "inbox-sweep.sh").write_text("sleep 6\necho 'Nothing new'\n", encoding="utf-8")
    _wait_status(leg, "Inbox sweep", "running", after=seen)
    _refresh(leg)
    time.sleep(1)
    leg.record("during_run", "Inbox sweep" in leg.eval(ATTENTION))
    _wait_status(leg, "Inbox sweep", "completed")
    leg.wait_for(f"!{ATTENTION}.includes('Inbox sweep')", 40, "the fixed routine to leave Needs attention")
    _refresh(leg)
    time.sleep(1.5)
    leg.record("cleared_by_success", "Inbox sweep" not in leg.eval(ATTENTION))
    leg.shot("after-success")
    _reload(leg)
    leg.record("still_cleared_after_reload", "Inbox sweep" not in leg.eval(ATTENTION))


def _mark(title: str) -> str:
    """Tag the row that opens *title* so a real click can reach it; returns the tag."""
    tag = title.lower().replace(" ", "-")
    return f"""(() => {{ const t = [...document.querySelectorAll('.routines-row-title')].find(e => e.innerText.trim() === {json.dumps(title)});
      t.closest('button').setAttribute('data-rig-row', {json.dumps(tag)}); return {json.dumps(json.dumps(tag))} }})()"""
