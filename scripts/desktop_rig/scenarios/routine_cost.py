"""What a routine costs, driven through the app's own controls: three run histories (the default
agent's "Inbox check" with its retry, the research agent's same-named unpriced one, the script-gated
watcher's quiet checks) each opened through a row's View, the edit sheet (a schedule change and a
run-limit change before saving, an unpriced route, a script-gated monitor), "Set up a script gate in
chat", a new routine's "Create in chat", and Settings ▸ Usage ▸ Routines with a confirmed Pause.

Needs routines with history in each leg's home, seeded after ``up`` (synthetic data only, through the
real cron producer; the job directory's ``harness/seed_routines3.py``). Each leg's job ids and home go
in through the environment, keyed by leg name:

    ROUTINE_COST_JOBS='{"head": {"inbox_big": "...", "inbox_small": "...", "watcher": "...", "digest": "...",
                                 "retry_session": "...", "home": "<leg home>/.hermes"}, "main": {...}}' \\
    ROUTINE_COST_VIDEO=head \\
    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_cost.py \\
        --expect "head.sheet_draft_has_checks=True" --expect "head.usage_rows=4"

``ROUTINE_COST_VIDEO`` names the legs to record: a CDP screencast of the whole flow, written as
``<run>/shots/<leg>-flow/`` frames plus ``frames.txt`` (an ffmpeg concat list with real durations).
Records per leg: every sheet's cost lines, the run table, the opened run, the gate chat's composer
text, the Routines card's rows and rank note, the Usage totals, and the jobs.json state after Pause.
"""

import base64
import json
import os
import threading
import time
from pathlib import Path

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

JOBS_BY_LEG = json.loads(os.environ.get("ROUTINE_COST_JOBS", "{}"))
VIDEO_LEGS = set(filter(None, os.environ.get("ROUTINE_COST_VIDEO", "").split(",")))
JOBS: dict = {}

PREVIEW = "[...document.querySelectorAll('[data-routine-cost] p')].map(p => p.innerText)"
SHEET = "!!document.querySelector('.routines-sheet h2')"

CURSOR = """(() => {
  if (document.getElementById('rig-cursor')) return true
  const dot = document.createElement('div')
  dot.id = 'rig-cursor'
  Object.assign(dot.style, { position: 'fixed', left: '50%', top: '50%', width: '18px', height: '18px',
    margin: '-9px 0 0 -9px', borderRadius: '50%', background: 'rgba(255,196,0,.85)',
    border: '2px solid #222', zIndex: 2147483647, pointerEvents: 'none',
    transition: 'left .45s ease, top .45s ease' })
  document.body.appendChild(dot)
  return true
})()"""


class Recorder:
    """Screencast of one leg on its own CDP socket, frames saved with their real timestamps."""

    def __init__(self, leg):
        request = leg._ws.request
        host, port = leg._ws.remote_address[:2]
        self.dir = leg.out_dir / f"{leg.name}-flow"
        self.dir.mkdir(exist_ok=True)
        self.ws = connect(f"ws://{host}:{port}{request.path}", max_size=128 * 1024 * 1024)
        self.frames: list[tuple[str, float]] = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.ws.send(json.dumps({"id": 1, "method": "Page.startScreencast",
                                 "params": {"format": "jpeg", "quality": 85, "everyNthFrame": 1}}))
        self.thread.start()

    def _loop(self):
        while not self.stop.is_set():
            try:
                msg = json.loads(self.ws.recv(timeout=0.5))
            except TimeoutError:
                continue
            except ConnectionClosed:
                return
            if msg.get("method") != "Page.screencastFrame":
                continue
            params = msg["params"]
            name = f"f{len(self.frames):05d}.jpg"
            (self.dir / name).write_bytes(base64.b64decode(params["data"]))
            self.frames.append((name, params["metadata"].get("timestamp") or time.time()))
            self.ws.send(json.dumps({"id": 2, "method": "Page.screencastFrameAck",
                                     "params": {"sessionId": params["sessionId"]}}))

    def close(self):
        self.stop.set()
        self.thread.join(timeout=3)
        try:
            self.ws.send(json.dumps({"id": 3, "method": "Page.stopScreencast"}))
        except ConnectionClosed:
            print(f"{self.dir.name}: the page closed before the screencast stopped")
        self.ws.close()
        lines = []
        for (name, stamp), nxt in zip(self.frames, self.frames[1:] + [(None, None)]):
            lines.append(f"file '{name}'")
            lines.append(f"duration {max(0.02, (nxt[1] - stamp) if nxt[1] else 2.0):.3f}")
        if self.frames:
            lines.append(f"file '{self.frames[-1][0]}'")
        (self.dir / "frames.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _shot(leg, name: str) -> None:
    """A still without the demo cursor (the video keeps it)."""
    leg.eval("(() => { const c = document.getElementById('rig-cursor'); if (c) c.style.display = 'none'; return true })()")
    leg.shot(name)
    leg.eval("(() => { const c = document.getElementById('rig-cursor'); if (c) c.style.display = ''; return true })()")


def _tag(leg, js_element: str, tag: str) -> bool:
    return bool(leg.eval(f"(() => {{ const e = {js_element}; if (!e) return false; e.setAttribute('data-rig', '{tag}'); return true }})()"))


def _tap(leg, tag: str, pause: float = 0.6) -> None:
    """Glide the on-screen cursor to the tagged element, then a trusted click on it."""
    leg.eval(CURSOR)
    leg.eval(f"""(() => {{ const e = document.querySelector('[data-rig="{tag}"]'); const r = e.getBoundingClientRect();
      const c = document.getElementById('rig-cursor'); c.style.left = (r.left + r.width / 2) + 'px';
      c.style.top = (r.top + r.height / 2) + 'px'; return true }})()""")
    time.sleep(pause)
    leg.click(selector=f'[data-rig="{tag}"]')


def _row(leg, job: str) -> None:
    """Click a routine's row in the list by the sheet-free path a user takes (its title, its agent)."""
    # The two "Inbox check" routines differ only by their agent tag.
    agent = {"inbox_big": "!t.includes('research')", "inbox_small": "t.includes('research')"}.get(job, "true")
    name = json.dumps(JOBS["names"][job])
    finder = (f"[...document.querySelectorAll('.routines-row')].find(b => {{ const t = b.innerText.toLowerCase(); "
              f"return b.innerText.includes({name}) && {agent} }})")
    # A selected routine's detail replaces the list: back to it by the page's own breadcrumb.
    back = "document.querySelector('button.portal-page-breadcrumb-link')"
    if not leg.eval(f"!!({finder})") and _tag(leg, back, "crumb"):
        _tap(leg, "crumb", 0.4)
    leg.wait_for(f"!!({finder})", 60, f"the {job} row")
    _tag(leg, finder, f"row-{job}")
    _tap(leg, f"row-{job}")
    time.sleep(1.5)


def _open_sheet(leg) -> None:
    _tag(leg, "[...document.querySelectorAll('button')].find(b => b.querySelector('.codicon-edit'))", "edit")
    _tap(leg, "edit")
    leg.wait_for(SHEET, 30, "the routine sheet")
    _settle_preview(leg)


def _settle_preview(leg, want: str = "", timeout: float = 12) -> list:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        lines = leg.eval(PREVIEW) or []
        if lines and (not want or any(want in line for line in lines)):
            break
        time.sleep(0.4)
    time.sleep(1.2)
    return leg.eval(PREVIEW) or []


def _close_sheet(leg) -> None:
    _tag(leg, "[...document.querySelectorAll('.routines-sheet-footer button')].find(b => b.innerText.trim() === 'Cancel')", "cancel")
    _tap(leg, "cancel", 0.3)
    time.sleep(1)


ROWS = "[...document.querySelectorAll('.routines-runs-row')].map(tr => tr.innerText)"


def _view(leg, row_js: str, tag: str) -> str | None:
    """Open a run row's chat by its own View button; the route it lands on."""
    if not _tag(leg, f"({row_js})?.querySelector('.routines-runs-action button')", tag):
        return None
    leg.eval(f"document.querySelector('[data-rig=\"{tag}\"]').style.opacity = '1'")
    _tap(leg, tag)
    leg.wait_for("location.hash.length > 3 && !location.hash.startsWith('#/cron')", 30, f"the run {tag} opened")
    time.sleep(3)
    return leg.eval("location.hash")


def _history(leg, job: str, prefix: str) -> None:
    _row(leg, job)
    leg.wait_for("!!document.querySelector('.routines-runs-table')", 60, f"the {job} run history")
    time.sleep(3)
    leg.record(f"{prefix}_rows", leg.eval(ROWS))
    leg.record(f"{prefix}_spend", leg.eval("document.querySelector('[data-routine-spend]')?.innerText ?? null"))
    _shot(leg, f"routine-runs{'' if prefix == 'runs' else '-' + prefix.removeprefix('runs_')}")


def _back_to_routines(leg) -> None:
    """The routine list, by the page's own breadcrumb when a routine's detail is still showing."""
    leg.goto("/cron")
    leg.dismiss_first_run()
    time.sleep(1.5)
    if _tag(leg, "document.querySelector('button.portal-page-breadcrumb-link')", "crumb"):
        _tap(leg, "crumb", 0.4)
    leg.wait_for("!!document.querySelector('.routines-row')", 60, "the routine list")


def _runs(leg) -> None:
    _history(leg, "inbox_big", "runs")
    leg.record("runs_header", leg.eval("[...document.querySelectorAll('.routines-runs-table th')].map(th => th.innerText)"))
    leg.record("routine_spend", leg.eval("document.querySelector('[data-routine-spend]')?.innerText ?? null"))
    retry_row = "[...document.querySelectorAll('.routines-runs-row')].find(tr => /Retry 1/.test(tr.innerText))"
    target = retry_row if leg.eval(f"!!({retry_row})") else "document.querySelectorAll('.routines-runs-row')[1]"
    leg.record("runs_retry_labelled", leg.eval(f"!!({retry_row})"))
    opened = _view(leg, target, "view")
    leg.record("run_opened", opened)
    leg.record("run_opened_is_retry", JOBS.get("retry_session", "~") in (opened or ""))
    # A run's chat names no repository: the seeded jobs run in a plain folder.
    leg.record("run_opened_composer_meta", leg.eval(
        "document.querySelector('[data-slot=\"composer-rich-input\"]')?.closest('form, [data-composer-target]')?.innerText ?? null"))
    _shot(leg, "run-opened")

    # The same-named routine on the research agent: its own runs, its unpriced spend, its own chats.
    _back_to_routines(leg)
    _history(leg, "inbox_small", "runs_research")
    opened = _view(leg, "document.querySelectorAll('.routines-runs-row')[0]", "view-research")
    leg.record("run_opened_research", opened)
    leg.record("run_opened_research_ok", bool(opened) and "profile=research" in opened
               and any(session in opened for session in JOBS.get("small_sessions", [])))
    _shot(leg, "run-opened-research")

    # The script-gated watcher: quiet checks carry no usage and no charge; its one model run opens its chat.
    _back_to_routines(leg)
    _history(leg, "watcher", "runs_watcher")
    rows = leg.eval(ROWS) or []
    leg.record("runs_watcher_quiet_uncharged", sum(1 for row in rows if "$" not in row and "token" not in row))
    model_row = "[...document.querySelectorAll('.routines-runs-row')].find(tr => /tokens/.test(tr.innerText))"
    opened = _view(leg, model_row, "view-watcher") if leg.eval(f"!!({model_row})") else None
    leg.record("run_opened_watcher", opened)
    leg.record("run_opened_watcher_ok", JOBS.get("watcher_session", "~") in (opened or ""))


def _create_in_chat(leg) -> None:
    """A new routine's "Create in chat" (on main too): the new chat's composer should hold the starter."""
    _back_to_routines(leg)
    _tag(leg, "[...document.querySelectorAll('button')].find(b => b.querySelector('.codicon-add') && /routine/i.test(b.innerText))", "new")
    _tap(leg, "new")
    leg.wait_for(SHEET, 30, "the new routine sheet")
    time.sleep(1)
    _tag(leg, "[...document.querySelectorAll('.routines-sheet-footer button')].find(b => b.innerText.trim() === 'Create in chat')", "create-chat")
    _tap(leg, "create-chat", 0.6)
    leg.wait_for("!!document.querySelector('[data-slot=\"composer-rich-input\"]')", 30, "the chat composer")
    text = _composer_text(leg, "routine")
    leg.record("create_chat_composer", text)
    leg.record("create_chat_has_starter", text.strip().startswith("Set up a routine"))
    _shot(leg, "create-chat")


def _composer_text(leg, want: str) -> str:
    deadline = time.monotonic() + 10
    text = ""
    while time.monotonic() < deadline and want not in text:
        text = leg.eval("document.querySelector('[data-slot=\"composer-rich-input\"]')?.innerText ?? ''") or ""
        time.sleep(0.4)
    time.sleep(1)
    return text


def _job_clock(leg) -> dict:
    home = Path(JOBS["home"])
    stores = {"default": home / "cron" / "jobs.json", "research": home / "profiles" / "research" / "cron" / "jobs.json"}
    return {f"{profile}:{job['name']}:{job['id']}": [job.get("last_run_at"), job.get("next_run_at")]
            for profile, path in stores.items()
            for job in json.loads(path.read_text(encoding="utf-8-sig")).get("jobs", [])}


def _sheets(leg) -> None:
    _back_to_routines(leg)
    _row(leg, "inbox_big")
    _open_sheet(leg)
    leg.record("sheet_big", leg.eval(PREVIEW))
    leg.record("sheet_big_has_gate", bool(leg.eval("!!document.querySelector('[data-routine-gate]')")))
    _shot(leg, "sheet-big")
    _close_sheet(leg)

    _row(leg, "inbox_small")
    _open_sheet(leg)
    leg.record("sheet_small", leg.eval(PREVIEW))
    _shot(leg, "sheet-small")
    # A run-limit change before saving: Advanced ▸ Run limit 3. An error toast left by an earlier View
    # (main's research-run View fails to resume) covers the sheet's lower rows, and a click on it lands
    # outside the sheet and closes it: record it, then dismiss it by its own close button.
    toasts = leg.eval("[...document.querySelectorAll('[data-slot=alert][data-variant=destructive]')].map(a => a.innerText)") or []
    leg.record("error_toasts_before_limit", toasts)
    leg.eval("[...document.querySelectorAll('[data-slot=alert][data-variant=destructive]')].forEach(a => a.querySelector('button')?.click())")
    time.sleep(0.8)
    _tag(leg, "[...document.querySelectorAll('.routines-advanced-disclosure button, .routines-advanced-disclosure summary')][0]", "advanced")
    leg.eval("document.querySelector('[data-rig=\"advanced\"]').scrollIntoView({ block: 'center' })")
    _tap(leg, "advanced", 0.4)
    leg.wait_for("!!document.getElementById('routine-run-limit')", 10, "the run limit field")
    _tag(leg, "document.getElementById('routine-run-limit')", "limit")
    leg.eval("document.querySelector('[data-rig=\"limit\"]').scrollIntoView({ block: 'center' })")
    _tap(leg, "limit", 0.4)
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Backspace", code="Backspace", windowsVirtualKeyCode=8)
    leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Backspace", code="Backspace", windowsVirtualKeyCode=8)
    leg.cdp("Input.insertText", text="3")
    leg.eval("document.querySelector('[data-routine-cost]')?.scrollIntoView({ block: 'center' })")
    leg.record("sheet_cap_edit", _settle_preview(leg, "3 left"))
    leg.record("sheet_cap_edit_capped", any("3 left" in line for line in leg.eval(PREVIEW) or []))
    _shot(leg, "sheet-cap-edit")
    _close_sheet(leg)

    _row(leg, "watcher")
    _open_sheet(leg)
    leg.record("sheet_watcher", leg.eval(PREVIEW))
    _shot(leg, "sheet-watcher")
    _close_sheet(leg)


def _draft_and_gate(leg) -> None:
    """Weekly digest, edited to every 5 minutes before saving: the day's checks and pace appear, then
    the frequent-routine action opens a chat with its agent, the request in the composer (not sent)."""
    _row(leg, "digest")
    _open_sheet(leg)
    leg.record("sheet_digest_before", leg.eval(PREVIEW))
    _tag(leg, "document.querySelector('.routines-when-frequency')", "frequency")
    _tap(leg, "frequency", 0.4)
    leg.wait_for("!!document.querySelector('[role=option]')", 10, "the frequency options")
    _tag(leg, "[...document.querySelectorAll('[role=option]')].find(o => o.innerText.trim() === 'Custom')", "custom")
    _tap(leg, "custom", 0.4)
    leg.wait_for("!!document.querySelector('input[aria-label=\"Custom\"]')", 10, "the custom schedule")
    _tag(leg, "document.querySelector('input[aria-label=\"Custom\"]')", "custom-input")
    _tap(leg, "custom-input", 0.3)
    leg.eval("(() => { const i = document.querySelector('[data-rig=\"custom-input\"]'); i.select(); return true })()")
    for char in "every 5m":
        leg.cdp("Input.insertText", text=char)
        time.sleep(0.08)
    leg.eval("document.querySelector('[data-routine-cost]')?.scrollIntoView({ block: 'center' })")
    lines = _settle_preview(leg, "288")
    leg.record("sheet_draft", lines)
    leg.record("sheet_draft_has_checks", any("288 checks in the next 24 hours" in line for line in lines))
    _shot(leg, "sheet-draft")
    if not _tag(leg, "document.querySelector('[data-routine-gate]')", "gate"):
        leg.record("gate_composer", None)
        _close_sheet(leg)
        return
    _tap(leg, "gate", 0.8)
    leg.wait_for("!!document.querySelector('[data-slot=\"composer-rich-input\"]')", 30, "the chat composer")
    text = _composer_text(leg, "script")
    leg.record("gate_composer", text)
    leg.record("gate_composer_names_routine", JOBS["digest"] in text and "Weekly digest" in text)
    leg.record("gate_composer_sent", leg.eval("document.querySelectorAll('[data-message-id]').length") or 0)
    _shot(leg, "gate-chat")


def _usage(leg) -> None:
    leg.goto("/settings?tab=usage")
    leg.dismiss_first_run()
    leg.wait_for("!!document.querySelector('.usage-settings-toolbar')", 60, "the Usage page")
    time.sleep(5)
    leg.record("usage_totals", leg.eval("document.querySelector('.usage-settings-panel')?.innerText ?? null"))
    rows = leg.eval("[...document.querySelectorAll('[data-usage-routines] tbody tr.usage-routines-row')].map(tr => tr.innerText)")
    leg.record("usage_rows", len(rows))
    leg.record("usage_table", rows)
    leg.record("usage_rank_note", leg.eval("document.querySelector('[data-routine-rank]')?.innerText ?? null"))
    leg.eval("document.querySelector('[data-usage-routines]')?.scrollIntoView({ block: 'start' })")
    time.sleep(1)
    _shot(leg, "usage-routines")
    if not rows:
        return
    big = JOBS["inbox_big"]
    _tag(leg, f"[...document.querySelectorAll('[data-routine-row=\"{big}\"] button')].find(b => b.innerText === 'Pause')", "pause")
    _tap(leg, "pause")
    time.sleep(1)
    leg.record("pause_confirm", leg.eval("document.querySelector('.usage-routines-confirm')?.innerText ?? null"))
    _shot(leg, "usage-pause-confirm")
    _tag(leg, "[...document.querySelectorAll('.usage-routines-confirm button')].find(b => b.innerText === 'Pause')", "confirm")
    _tap(leg, "confirm")
    leg.wait_for(f"(document.querySelector('[data-routine-row=\"{big}\"]')?.innerText ?? '').includes('Paused')", 20, "the paused row")
    time.sleep(1.5)
    leg.record("usage_after_pause", leg.eval("[...document.querySelectorAll('[data-usage-routines] tbody tr.usage-routines-row')].map(tr => tr.innerText)"))
    _shot(leg, "usage-paused")
    home = Path(JOBS["home"])
    stores = {"default": home / "cron" / "jobs.json", "research": home / "profiles" / "research" / "cron" / "jobs.json"}
    state = {}
    for profile, path in stores.items():
        for job in json.loads(path.read_text(encoding="utf-8-sig")).get("jobs", []):
            state[f"{profile}:{job['name']}:{job['id']}"] = {"enabled": job.get("enabled"), "state": job.get("state")}
    leg.record("jobs_after_pause", state)
    leg.record("paused_only_selected", all(
        (value["state"] == "paused") == key.endswith(f":{big}") for key, value in state.items()))


def run(leg):
    JOBS.clear()
    JOBS.update(JOBS_BY_LEG[leg.name])
    JOBS["names"] = {"inbox_big": "Inbox check", "inbox_small": "Inbox check", "watcher": "Site watcher",
                     "digest": "Weekly digest"}
    leg.switch_machine(None)
    leg.goto("/cron")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()
    leg.wait_text("Inbox check", 60)
    clock = _job_clock(leg)
    leg.record("jobs_clock_at_start", clock)
    recorder = Recorder(leg) if leg.name in VIDEO_LEGS else None
    try:
        leg.eval(CURSOR)
        time.sleep(1)
        _runs(leg)
        _sheets(leg)
        _draft_and_gate(leg)
        _create_in_chat(leg)
        # No routine fired mid-shoot (each next run is its schedule's real one), so every figure is the seed's.
        leg.record("no_fire_during_shoot", all(_job_clock(leg)[key][0] == value[0] for key, value in clock.items()))
        _usage(leg)
        time.sleep(1.5)
    finally:
        if recorder:
            recorder.close()
            leg.record("video_frames", len(recorder.frames))
