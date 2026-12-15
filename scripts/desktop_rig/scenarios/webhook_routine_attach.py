"""Attach webhooks to an existing routine, then read them back on the routine's page.

Creates two routines through the app's own cron API, opens Webhooks → New subscription and, when
the form offers it, picks "Run an existing routine" + the first routine; a second webhook is created
through the app's own webhooks API with the same routine id (a backend that drops ``cron_job``
stores an unbound agent route instead). Then opens the routine's page, pauses it, and records what
each leg shows. The legs need the webhook platform enabled in their home's config.yaml first.

    just desktop-rig shoot scripts/desktop_rig/scenarios/webhook_routine_attach.py \\
        --expect "head.bound_routes=github-push,sentry-alert" --expect "head.incoming=github-push,sentry-alert" \\
        --expect "head.paused_note=true" --expect "head.form_hides_delivery=true"

``RIG_RECORD_LEGS=<leg>[,<leg>]`` also captures a continuous take of that leg (CDP screenshots on a
second socket, ~6 fps, real timing) into ``<run>/shots/<leg>-take/``.
"""

import json
import os
import threading
import time
from pathlib import Path

from websockets.sync.client import connect

ROUTINES = """(async () => { const c = await import('/src/api/cron.ts');
  const make = (name, prompt, schedule) => c.createCronJob({ name, prompt, schedule });
  const a = await make('PR triage %(tok)s', 'Review the new pull request activity and say what needs attention.', 'every 6h');
  const b = await make('Weekly digest %(tok)s', 'Write the weekly project digest.', '0 9 * * 1');
  const all = await c.getCronJobs();
  const find = id => all.find(j => j.id === id) || {};
  return [a.id, find(a.id).profile || 'default', b.id] })()"""

CURSOR = """(() => { if (window.__rigCursor) return true;
  const d = document.createElement('div'); window.__rigCursor = d;
  Object.assign(d.style, { position: 'fixed', left: '0', top: '0', width: '18px', height: '18px', borderRadius: '50%',
    background: 'rgba(80,140,255,0.55)', border: '2px solid white', boxShadow: '0 0 6px rgba(0,0,0,0.5)',
    zIndex: '2147483647', pointerEvents: 'none', transform: 'translate(-100px,-100px)', transition: 'transform 120ms' });
  document.body.appendChild(d);
  document.addEventListener('mousemove', e => { d.style.transform = `translate(${e.clientX - 9}px, ${e.clientY - 9}px)` }, true);
  return true })()"""


class Recorder:
    """A second CDP client on the leg's page, screenshotting it until stopped."""

    def __init__(self, leg, out: Path):
        state = json.loads((leg.out_dir.parent / "state.json").read_text(encoding="utf-8-sig"))
        url = next(row["page_ws"] for row in state["legs"] if row["name"] == leg.name)
        self.ws = connect(url, max_size=128 * 1024 * 1024, open_timeout=20)
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.stop_flag = threading.Event()
        self.frames: list[tuple[float, str]] = []
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        import base64

        n = 0
        while not self.stop_flag.is_set():
            n += 1
            self.ws.send(json.dumps({"id": n, "method": "Page.captureScreenshot", "params": {"format": "jpeg", "quality": 85}}))
            while True:
                msg = json.loads(self.ws.recv(timeout=30))
                if msg.get("id") == n:
                    break
            if "result" in msg:
                path = self.out / f"f{n:05d}.jpg"
                path.write_bytes(base64.b64decode(msg["result"]["data"]))
                self.frames.append((time.monotonic(), path.name))
            time.sleep(0.12)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_flag.set()
        self.thread.join(timeout=60)
        self.ws.close()
        lines = []
        for (t0, name), (t1, _) in zip(self.frames, self.frames[1:] + [(self.frames[-1][0] + 1.0, "")]):
            lines += [f"file '{name}'", f"duration {max(t1 - t0, 0.04):.3f}"]
        lines.append(f"file '{self.frames[-1][1]}'")
        (self.out / "frames.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def reload(leg) -> None:
    """Reload the renderer and wait for the NEW document (the old one passes every DOM wait)."""
    leg.eval("window.__rigReload = true; setTimeout(() => location.reload(), 50); true")
    ready = """typeof window.__rigReload === 'undefined' && !!document.querySelector('[data-slot="global-nav"]')"""
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            if leg.eval(ready):
                break
        except RuntimeError:  # the old document's context is torn down mid-reload
            pass
        time.sleep(0.5)
    else:
        raise TimeoutError("renderer reload")
    time.sleep(4)
    leg.dismiss_first_run()
    leg.eval(CURSOR)


def type_into(leg, selector: str, text: str) -> None:
    leg.click(selector=selector)
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.3)


def visible(leg, selector: str) -> bool:
    return bool(leg.eval(f"""[...document.querySelectorAll({json.dumps(selector)})]
        .some(e => e.getBoundingClientRect().width > 0)"""))


def names(leg, selector: str) -> str:
    return ",".join(leg.eval(f"""[...document.querySelectorAll({json.dumps(selector)})]
        .filter(e => e.getBoundingClientRect().width > 0).map(e => e.innerText.trim())""") or [])


def flow(leg, tok: str) -> None:
    routine_id, profile, _other = leg.eval(ROUTINES % {"tok": tok})
    leg.record("routine_profile", profile)
    leg.eval(CURSOR)

    leg.goto("/webhooks")
    leg.wait_text("Webhooks", 30)
    time.sleep(1.5)
    leg.click("New subscription")
    leg.wait_for("!!document.querySelector('#webhook-name')", 20, "the create form")
    type_into(leg, "#webhook-name", "github-push")
    offers_routine = visible(leg, "#webhook-destination")
    leg.record("offers_routine", offers_routine)
    if offers_routine:
        leg.click(selector="#webhook-destination")
        leg.click("Run an existing routine")
        leg.wait_for("!document.querySelector('#webhook-routine')?.disabled", 20, "the routine picker")
        leg.click(selector="#webhook-routine")
        leg.click(f"PR triage {tok}")
        time.sleep(0.5)
        leg.record("form_hides_delivery", not visible(leg, "#webhook-deliver") and not visible(leg, "#webhook-skills"))
    type_into(leg, "#webhook-events", "pull_request")
    type_into(leg, "#webhook-prompt", "PR #{number} was {action}")
    time.sleep(0.6)
    leg.shot("create-form")
    leg.click("Create")
    leg.wait_for("document.body.innerText.includes('Subscription created')", 30, "the created confirmation")
    time.sleep(1.0)
    leg.click("Done")

    # The second webhook goes through the app's own API with the same routine id.
    leg.eval(f"""(async () => (await import('/src/api/messaging.ts')).createWebhook(
        {{ name: 'sentry-alert', events: ['issue'], cron_job: {json.dumps(routine_id)} }}))()""")
    stored = leg.eval("""(async () => (await (await import('/src/api/messaging.ts')).getWebhooks())
        .subscriptions.map(s => [s.name, s.cron_job || null]))()""")
    leg.record("stored", stored)
    leg.record("bound_routes", ",".join(sorted(n for n, job in stored if job == routine_id)))

    reload(leg)  # the page reads the API-made route back from the backend, not from its own cache
    leg.goto("/webhooks")
    leg.wait_text("sentry-alert", 30)
    leg.click("github-push")
    time.sleep(1.5)
    leg.shot("webhook-detail")

    leg.goto("/cron")
    time.sleep(1.0)
    leg.eval(f"""(async () => {{ (await import('/src/app/routines/routines-store.ts'))
        .selectRoutine({{ id: {json.dumps(routine_id)}, profile: {json.dumps(profile)} }}); return true }})()""")
    leg.wait_text(f"PR triage {tok}", 30)
    try:
        leg.wait_for("!!document.querySelector('.routines-webhooks-row')", 15, "incoming webhooks")
    except TimeoutError:
        pass  # a build without the section: record what it shows instead
    time.sleep(1.5)
    leg.record("incoming", names(leg, ".routines-webhooks-name"))
    leg.shot("routine-page")

    leg.click(selector='.routines-detail-header button[aria-label^="Pause"]')
    leg.wait_for(f"""(async () => {{ const c = await import('/src/api/cron.ts');
        const j = (await c.getCronJobs()).find(j => j.id === {json.dumps(routine_id)});
        return !!j && j.enabled === false }})()""", 30, "the routine paused")
    time.sleep(2.0)
    leg.record("paused_note", leg.eval("document.body.innerText.includes('suppressed, not run')"))
    leg.shot("routine-paused")


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()
    tok = f"r{int(time.time()) % 100000}"
    record = leg.name in [s.strip() for s in os.environ.get("RIG_RECORD_LEGS", "").split(",") if s.strip()]
    if record:
        with Recorder(leg, leg.out_dir / f"{leg.name}-take"):
            time.sleep(1.0)
            flow(leg, tok)
            time.sleep(1.5)
    else:
        flow(leg, tok)
