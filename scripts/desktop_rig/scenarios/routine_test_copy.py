"""Run now's review on a routine that sends to a team chat: run a test copy instead.

Each leg creates its own paused routine with a made-up team-chat destination (a per-shoot token
in the name), opens it on the Routines page and presses Run. Where the review offers "Run a test
copy", the leg clicks it and waits for the copy's run. It records the original routine before and
after (state, next run, destination, run count) and the copy's delivery and run count. Every step
is a numbered frame (``frame-NN``), so the frames can be joined into a flow video:

    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_test_copy.py \\
        --expect "head.test_copy_offered=True" --expect "head.original_unchanged=True" \\
        --expect "head.copy_deliver=local"
"""

import json
import time

# A made-up team chat: the rig home has no Telegram credentials, so no leg can actually reach it.
AUDIENCE = "telegram:-1001234567890"
DIALOG = "document.querySelector('[role=\"alertdialog\"], [role=\"dialog\"]')"
TEST_COPY = "Run a test copy"


def _escape(leg) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
    time.sleep(0.4)


def _jobs(leg, token: str) -> list:
    return leg.eval(f"""(async () => {{ const h = await import('/src/hermes.ts');
        const all = (await h.getCronJobs()).filter(x => (x.name || '').includes({json.dumps(token)}));
        return Promise.all(all.map(async j => ({{ id: j.id, name: j.name, state: j.state, enabled: j.enabled,
            deliver: j.deliver, next_run_at: j.next_run_at ?? null, last_run_at: j.last_run_at ?? null,
            last_delivery_error: j.last_delivery_error ?? null,
            runs: (await h.getCronJobRuns(j.id, 20).catch(() => [])).length }}))) }})()""")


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
    token = f"Weekly team mail t{int(time.time())}"
    job_id = leg.eval(f"""(async () => {{ const h = await import('/src/hermes.ts');
        const job = await h.createCronJob({{ name: {json.dumps(token)}, prompt: 'Write the weekly team update.',
                                             schedule: '0 9 * * 1', deliver: {json.dumps(AUDIENCE)} }});
        await h.pauseCronJob(job.id); return job.id }})()""")
    before = next(j for j in _jobs(leg, token) if j["id"] == job_id)
    leg.record("original_before", before)
    leg.goto("/cron")
    leg.assert_redesign_shell()
    leg.wait_text(token, 60)
    frame(1)
    box = leg.eval(f"""(() => {{ const e = [...document.querySelectorAll('button,[role=button],a,[role=option],li')]
        .filter(e => e.getBoundingClientRect().width > 0 && e.innerText?.includes({json.dumps(token)}))
        .sort((a, b) => a.innerText.length - b.innerText.length)[0]; e.scrollIntoView({{block: 'center'}});
        const r = e.getBoundingClientRect(); return {{x: r.x + r.width / 3, y: r.y + r.height / 2}} }})()""")
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=box["x"], y=box["y"], button="left", clickCount=1)
    run_buttons = """(() => [...document.querySelectorAll('button')].filter(e => e.getBoundingClientRect().width > 0)
        .map(e => (e.innerText || e.getAttribute('aria-label') || '').trim())
        .find(t => t === 'Run routine' || t === 'Run now') ?? null)()"""
    leg.wait_for(f"!!{run_buttons}", 30, "the routine's Run button")
    time.sleep(1.0)
    frame(2)
    leg.click(leg.eval(run_buttons))
    leg.wait_for(f"!!{DIALOG}", 20, "the review")
    time.sleep(1.0)
    leg.record("review_text", leg.eval(f"{DIALOG}.innerText"))
    offered = bool(leg.eval(f"""[...{DIALOG}.querySelectorAll('button')].some(b => b.innerText.trim() === {json.dumps(TEST_COPY)})"""))
    leg.record("test_copy_offered", offered)
    frame(3)
    if not offered:
        leg.click("Cancel")
        time.sleep(1.5)
        frame(2)
        return
    leg.click(TEST_COPY)
    deadline = time.monotonic() + 90
    copies: list = []
    while time.monotonic() < deadline:
        copies = [j for j in _jobs(leg, token) if j["id"] != job_id]
        if copies and copies[0]["runs"]:
            break
        time.sleep(1.0)
    time.sleep(2.0)
    frame(2)
    # The original's own page: still paused, same destination, no run in its history.
    frame(2)
    # Back to the list through the breadcrumb: the copy sits beside the original, paused.
    leg.eval("""(() => { const b = [...document.querySelectorAll('main a, main button, nav[aria-label] a')]
        .find(e => e.innerText?.trim() === 'Routines' && e.getBoundingClientRect().width > 0); b?.click() })()""")
    try:
        leg.wait_text("(test copy)", 20)
        leg.record("copy_listed", True)
    except TimeoutError:
        leg.record("copy_listed", False)
    frame(3)
    after = next(j for j in _jobs(leg, token) if j["id"] == job_id)
    leg.record("original_after", after)
    leg.record("original_unchanged", after == before)
    copy = copies[0] if copies else {}
    leg.record("copy", copy)
    leg.record("copy_deliver", copy.get("deliver"))
    leg.record("copy_runs", copy.get("runs"))
    leg.record("copy_state", copy.get("state"))
