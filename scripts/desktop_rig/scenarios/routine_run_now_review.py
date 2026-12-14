"""Run now on a paused routine: what happens before and after the click.

Each leg creates its own paused routine (a per-shoot token in the name), opens it on the Routines
page and presses its Run button. Where the leg shows a review first, it cancels once (and reads the
routine back to prove nothing ran), then presses Run again and confirms "Run once". It records
the routine's state and run count afterwards. Every step is a numbered frame (``frame-NN``), so
the frames can be joined into a flow video:

    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_run_now_review.py \\
        --expect "head.review_shown=True" --expect "head.runs_after_cancel=0" \\
        --expect "head.state_after=paused"
"""

import json
import time

DIALOG = "document.querySelector('[role=\"alertdialog\"], [role=\"dialog\"]')"


def _escape(leg) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
    time.sleep(0.4)


def _job(leg, job_id: str) -> dict:
    return leg.eval(f"""(async () => {{ const h = await import('/src/hermes.ts');
        const j = (await h.getCronJobs()).find(x => x.id === {json.dumps(job_id)});
        const runs = await h.getCronJobRuns({json.dumps(job_id)}, 20).catch(() => []);
        return {{ state: j?.state ?? null, enabled: j?.enabled ?? null, runs: runs.length,
                  last_run_at: j?.last_run_at ?? null }} }})()""")


class _Frames:
    def __init__(self, leg):
        self.leg, self.n = leg, 0

    def __call__(self, hold: int = 1) -> None:
        for _ in range(hold):
            self.n += 1
            self.leg.shot(f"frame-{self.n:02d}")


def run(leg):
    frame = _Frames(leg)
    _escape(leg)
    leg.goto("/")
    leg.dismiss_first_run()
    token = f"Weekly team mail r{int(time.time())}"
    job_id = leg.eval(f"""(async () => {{ const h = await import('/src/hermes.ts');
        const job = await h.createCronJob({{ name: {json.dumps(token)}, prompt: 'Write the weekly team update.',
                                             schedule: '0 9 * * 1', deliver: 'local' }});
        await h.pauseCronJob(job.id); return job.id }})()""")
    leg.record("job_before", _job(leg, job_id))
    leg.goto("/cron")
    leg.assert_redesign_shell()
    leg.wait_text(token, 60)
    leg.eval(f"""(() => {{ const e = [...document.querySelectorAll('button,[role=button],a,[role=option],li,[data-slot]')]
        .filter(e => e.getBoundingClientRect().width > 0 && e.innerText?.includes({json.dumps(token)}))
        .sort((a, b) => a.innerText.length - b.innerText.length)[0]; e.click(); return true }})()""")
    time.sleep(1.5)
    frame(2)
    run_label = leg.eval("""(() => [...document.querySelectorAll('button')].filter(e => e.getBoundingClientRect().width > 0)
        .map(e => e.innerText.trim()).find(t => t === 'Run routine' || t === 'Run now') ?? null)()""")
    leg.record("run_button", run_label)
    leg.click(run_label)
    time.sleep(1.5)
    shown = bool(leg.eval(f"!!{DIALOG}"))
    leg.record("review_shown", shown)
    frame(3)
    if shown:
        leg.record("review_text", leg.eval(f"{DIALOG}.innerText"))
        leg.click("Cancel")
        time.sleep(2.0)
        leg.record("runs_after_cancel", _job(leg, job_id)["runs"])
        frame(2)
        leg.click(run_label)
        leg.wait_for(f"!!{DIALOG}", 20, "the review again")
        frame(2)
        leg.click("Run once")
    deadline = time.monotonic() + 60
    after = _job(leg, job_id)
    while time.monotonic() < deadline and not after["runs"]:
        time.sleep(1.0)
        after = _job(leg, job_id)
    time.sleep(2.0)
    frame(3)
    after = _job(leg, job_id)
    leg.record("runs_after", after["runs"])
    leg.record("state_after", after["state"])
    leg.record("enabled_after", after["enabled"])
