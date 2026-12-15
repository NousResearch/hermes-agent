"""Routines: a Manual routine (no clock) is created, run twice by hand, paused and resumed.

Every leg opens New routine > Blank and the Frequency list (main has no Manually). A leg whose list
offers Manually goes on: create it, open it, press Run now twice, then Pause and Resume, reading back
the Frequency and Next run facts and the run count after each step. Set ``RIG_VIDEO=1`` to also
save the whole take as ``<run>/shots/<leg>-manual-flow.mp4`` (CDP screencast frames, real timing):

    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_manual_schedule.py \\
        --expect "head.has_manual=true" --expect "head.next_run=When you run it" \\
        --expect "head.succeeded_runs=2" --expect "head.next_run_after_resume=When you run it"
"""

import base64
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

NAME = "Ticket digest"
INSTRUCTION = "Summarise new support tickets in one line."
OPTIONS = "[...document.querySelectorAll('[role=option]')].map(e => e.innerText.trim())"
FACTS = """(() => { const card = document.querySelector('.routines-summary'); if (!card) return null;
  const terms = [...card.querySelectorAll('dt')].map(e => e.innerText.trim());
  const values = [...card.querySelectorAll('dd')].map(e => e.innerText.trim());
  return Object.fromEntries(terms.map((t, i) => [t, values[i]])) })()"""
SUCCEEDED = "[...document.querySelectorAll('*')].filter(e => e.children.length === 0 && e.textContent?.trim().toLowerCase() === 'succeeded').length"


class Screencast:
    """Real-time frames of the take: CDP ``Page.screencastFrame`` events, acked as they arrive."""

    def __init__(self, leg):
        self.leg, self.frames = leg, []
        ws, plain = leg._ws, leg.cdp

        def cdp(method, **params):
            leg._next += 1
            mine = leg._next
            ws.send(json.dumps({"id": mine, "method": method, "params": params}))
            while True:
                msg = json.loads(ws.recv(timeout=90))
                if self._frame(msg):
                    continue
                if msg.get("id") == mine:
                    if "error" in msg:
                        raise RuntimeError(f"{method}: {msg['error']}")
                    return msg.get("result", {})

        self._plain, leg.cdp = plain, cdp
        leg.cdp("Page.startScreencast", format="jpeg", quality=85, everyNthFrame=1)

    def _frame(self, msg) -> bool:
        if msg.get("method") != "Page.screencastFrame":
            return False
        params = msg["params"]
        self.frames.append((params["metadata"]["timestamp"], params["data"]))
        self.leg._next += 1
        self.leg._ws.send(json.dumps({"id": self.leg._next, "method": "Page.screencastFrameAck",
                                      "params": {"sessionId": params["sessionId"]}}))
        return True

    def pump(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            try:
                self._frame(json.loads(self.leg._ws.recv(timeout=left)))
            except TimeoutError:
                return

    def save(self, path: Path) -> None:
        self.leg.cdp("Page.stopScreencast")
        self.leg.cdp = self._plain
        frames_dir = path.with_suffix(".frames")
        shutil.rmtree(frames_dir, ignore_errors=True)
        frames_dir.mkdir(parents=True)
        lines = []
        for i, (stamp, data) in enumerate(self.frames):
            name = frames_dir / f"{i:05d}.jpg"
            name.write_bytes(base64.b64decode(data))
            nxt = self.frames[i + 1][0] if i + 1 < len(self.frames) else stamp + 2.0
            lines += [f"file '{name}'", f"duration {max(nxt - stamp, 0.02):.3f}"]
        lines.append(f"file '{frames_dir / f'{len(self.frames) - 1:05d}.jpg'}'")
        listing = frames_dir / "frames.txt"
        listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
        subprocess.run([os.environ.get("RIG_FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(listing), "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "18",
                        "-movflags", "+faststart", str(path)], check=True, timeout=300)


def _type_into(leg, selector: str, text: str) -> None:
    leg.eval(f"document.querySelector({json.dumps(selector)}).focus()")
    leg.cdp("Input.insertText", text=text)


def _wait_runs(leg, wait, count: int) -> None:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if leg.eval(SUCCEEDED) >= count and not leg.eval("document.body.innerText.includes('Running now')"):
            return
        wait(1.0)
    raise RuntimeError(f"[{leg.name}] {count} succeeded run(s) never showed")


def run(leg):
    leg.goto("/")
    leg.dismiss_first_run()
    cast = Screencast(leg) if os.environ.get("RIG_VIDEO") else None
    wait = cast.pump if cast else time.sleep
    leg.click("Routines")
    wait(1.5)
    leg.click("New routine")
    wait(1.0)
    leg.click(selector='label.routines-tile:has(input[value="blank"])')
    wait(1.0)
    _type_into(leg, "#routine-name", NAME)
    _type_into(leg, "#routine-instruction", INSTRUCTION)
    wait(0.8)
    leg.click(selector='[aria-label="Frequency"]')
    leg.wait_for(f"{OPTIONS}.length > 0", 15, "frequency options")
    wait(1.0)
    options = leg.eval(OPTIONS)
    leg.record("frequency_options", options)
    leg.record("has_manual", "Manually" in options)
    leg.shot("frequency-options")
    if "Manually" not in options:
        if cast:
            cast.save(leg.out_dir / f"{leg.name}-manual-flow.mp4")
        return
    leg.click("Manually")
    wait(1.2)
    leg.record("sheet_readback", leg.dom_text(".routines-readback"))
    leg.shot("sheet-manual")
    leg.click("Create routine")
    wait(2.5)
    if leg.eval(FACTS) is None:
        leg.click(NAME)
        leg.wait_for(f"{FACTS} !== null", 20, "routine detail")
    wait(1.0)
    facts = leg.eval(FACTS)
    leg.record("frequency", facts.get("Frequency"))
    leg.record("next_run", facts.get("Next run"))
    leg.shot("detail-manual")
    for n in (1, 2):
        leg.click("Run now")
        _wait_runs(leg, wait, n)
        wait(1.5)
    leg.record("succeeded_runs", leg.eval(SUCCEEDED))
    leg.record("next_run_after_runs", leg.eval(FACTS).get("Next run"))
    leg.shot("two-runs")
    leg.click(selector='button[aria-label="Pause routine"]')
    wait(2.0)
    leg.record("next_run_paused", leg.eval(FACTS).get("Next run"))
    leg.wait_for("!!document.querySelector('button[aria-label^=\"Resume\"]')", 15, "resume button")
    leg.shot("paused")
    leg.click(selector='button[aria-label^="Resume"]')
    wait(2.5)
    leg.record("next_run_after_resume", leg.eval(FACTS).get("Next run"))
    leg.record("succeeded_after_resume", leg.eval(SUCCEEDED))
    leg.shot("resumed")
    if cast:
        cast.save(leg.out_dir / f"{leg.name}-manual-flow.mp4")
