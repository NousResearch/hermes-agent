"""A routine's run history: each run's result in place, an outcome filter, and interrupted attempts.

Each leg creates one routine through the app's cron API and fires it four times through the real trigger route
(the rig's fake model answers every run with ``done``). The scheduler ledger then gets the verdicts the
fires cannot produce on a loopback rig, written straight to the leg's ledger: the oldest send failed,
one run chose silence (delivery suppressed), and the newest run's owner died mid-run, so the ledger's
real dead-owner sweep marks it interrupted with its transcript intact. A fifth attempt dies before any
transcript exists. On head the Result toggle shows the answer, "No change" and "Ran · Not delivered";
the Show filter finds the old delivery failure and both interrupted attempts; only the
transcript-backed one opens a chat, and nothing reruns. The base leg shows the same rows without
results or a filter. A second CDP session records the window continuously (about 8 fps).

    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_run_results.py \\
        --expect "head.filter=True" --expect "head.not_delivered_rows=1" --expect "head.interrupted_rows=2" \\
        --expect "head.opened_transcript=True" --expect "head.attempts_after=5" --expect "base.filter=False"
"""

import base64
import json
import os
import subprocess
import threading
import time
from pathlib import Path

from websockets.sync.client import connect

TREE = Path(__file__).resolve().parents[3]
ROWS = "[...document.querySelectorAll('tr.routines-runs-row')]"
ROW_TEXT = f"{ROWS}.map(r => r.innerText.replace(/\\s+/g, ' ').trim())"
RESULTS = ("[...document.querySelectorAll('[data-run-result]')]"
           ".map(r => [r.dataset.runResult, r.innerText.replace(/\\s+/g, ' ').trim()])")


class _Recorder:
    """Continuous capture on its own CDP socket: frames land at wall-clock pace, not per step."""

    def __init__(self, leg, fps: float = 8.0):
        host, port = leg._ws.remote_address[:2]
        self._ws = connect(f"ws://{host}:{port}{leg._ws.request.path}", max_size=128 * 1024 * 1024)
        self._dir = leg.out_dir / f"{leg.name}-video"
        self._dir.mkdir(exist_ok=True)
        self._gap = 1.0 / fps
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        n = 0
        while not self._stop.is_set():
            started = time.time()
            n += 1
            self._ws.send(json.dumps({"id": n, "method": "Page.captureScreenshot", "params": {"format": "jpeg", "quality": 85}}))
            while True:
                msg = json.loads(self._ws.recv(timeout=30))
                if msg.get("id") == n:
                    break
            data = msg.get("result", {}).get("data")
            if data:
                (self._dir / f"{time.time():.3f}.jpg").write_bytes(base64.b64decode(data))
            time.sleep(max(0.0, self._gap - (time.time() - started)))

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=40)
        self._ws.close()


def _home(leg) -> Path:
    return leg.out_dir.parent / "legs" / leg.name / "home"


def _hermes_py(leg, code: str) -> str:
    """Run *code* with this tree's interpreter against the LEG's home only (no inherited keys)."""
    home = _home(leg)
    env = {"HOME": str(home), "HERMES_HOME": str(home / ".hermes"), "PATH": os.environ.get("PATH", ""),
           "LANG": "C.UTF-8", "TMPDIR": str(leg.out_dir)}
    proc = subprocess.run([str(TREE / "scripts" / "run-in-hermes-env"), "python", "-c", code], cwd=TREE, env=env,
                          capture_output=True, text=True, timeout=180, check=False)
    if proc.returncode:
        raise RuntimeError(f"[{leg.name}] seed failed: {proc.stderr[-2000:]}")
    return proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""


def _api(leg, path: str, method: str = "GET"):
    return leg.eval(f"window.hermesDesktop.api({{path: {json.dumps(path)}, method: {json.dumps(method)}}})"
                    ".then(r => r, e => ({refused: String(e && e.message || e)}))")


def _press(leg, target_js: str, what: str) -> None:
    """A real mouse press at the target's centre (the element must be the hit target there)."""
    box = leg.wait_for(f"""(() => {{ const e = {target_js}; if (!e) return null;
        e.scrollIntoView({{block: 'center'}}); const r = e.getBoundingClientRect();
        const x = r.left + r.width / 2, y = r.top + r.height / 2; const hit = document.elementFromPoint(x, y);
        return hit && (e === hit || e.contains(hit)) ? [x, y] : null }})()""", 15, what)
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=box[0], y=box[1], button="left", clickCount=1)
    time.sleep(1.2)


def _row_button(row: int, label: str) -> str:
    return (f"[...({ROWS})[{row}]?.querySelectorAll('button') ?? []]"
            f".find(b => b.innerText.trim() === {json.dumps(label)})")


def _pick_filter(leg, label: str) -> None:
    _press(leg, "document.querySelector('button[aria-label=\"Show\"]')", "the Show filter")
    _press(leg, f"[...document.querySelectorAll('[role=option]')].find(o => o.innerText.trim() === {json.dumps(label)})",
           f"the {label} option")
    time.sleep(2)


def _cron(leg, call: str):
    """Call the app's own cron API module (the same scoped requests the Routines page makes)."""
    return leg.eval(f"import('/src/api/cron.ts').then(m => m.{call})")


def _seed(leg) -> str:
    return _cron(leg, "createCronJob({prompt: 'Check the inbox for anything urgent', schedule: 'every 24h', "
                      "deliver: 'local', name: 'Inbox check'}).then(j => j.id)")


def _fire(leg, job: str, count: int) -> None:
    for n in range(count):
        before = len(json.loads(_hermes_py(leg, f"""
import json
from cron import executions
print(json.dumps([e['id'] for e in executions.list_executions(job_id={job!r})]))
""")))
        _cron(leg, f"triggerCronJob({json.dumps(job)}).then(() => true)")
        deadline = time.time() + 120
        while True:
            states = json.loads(_hermes_py(leg, f"""
import json
from cron import executions
print(json.dumps([e['status'] for e in executions.list_executions(job_id={job!r})]))
"""))
            if len(states) > before and all(s not in ("claimed", "running") for s in states):
                break
            if time.time() > deadline:
                raise RuntimeError(f"[{leg.name}] fire {n} never finished: {states}")
            time.sleep(1.5)


def _verdicts(leg, job: str) -> dict:
    """Oldest send failed; one silent run; the newest owner died mid-run; a fifth died before any transcript."""
    return json.loads(_hermes_py(leg, f"""
import json, subprocess, sys
from cron import executions
runs = sorted(executions.list_executions(job_id={job!r}), key=lambda e: e['claimed_at'])
unsent, sent, quiet, died = [r['id'] for r in runs[-4:]]
gone = subprocess.Popen([sys.executable, '-c', '']); gone.wait()
blank = executions.create_execution({job!r}, source='rig')['id']
executions.mark_execution_running(blank)
with executions._transaction() as conn:
    for eid, outcome in ((unsent, 'failed'), (sent, 'delivered'), (quiet, 'suppressed')):
        conn.execute('UPDATE executions SET delivery_outcome=? WHERE id=?', (outcome, eid))
    for eid in (died, blank):
        conn.execute("UPDATE executions SET status='running', finished_at=NULL, error=NULL, delivery_outcome=NULL,"
                     " process_id='gone', pid=?, process_started_at=NULL WHERE id=?", (gone.pid, eid))
recovered = executions.recover_interrupted_executions()
print(json.dumps({{'unsent': unsent, 'sent': sent, 'quiet': quiet, 'died': died, 'blank': blank,
                  'recovered': recovered}}))
"""))


def _attempts(leg, job: str) -> int:
    return int(_hermes_py(leg, f"""
from cron import executions
print(len(executions.list_executions(job_id={job!r})))
"""))


def _open_routine(leg, job: str, rows: int) -> None:
    leg.goto("/")
    leg.assert_redesign_shell(timeout=120)
    for attempt in range(3):
        try:
            leg.dismiss_first_run()
            break
        except RuntimeError:
            if attempt == 2:
                raise
            time.sleep(4)
    leg.eval(f"import('/src/store/cron.ts').then(m => m.setCronFocusJobId({json.dumps(job)}))")
    leg.goto("/cron")
    leg.wait_for(f"{ROWS}.length >= {rows}", 60, f"{rows} run rows")
    time.sleep(2)


def run(leg):
    is_head = not leg.name.endswith("base")
    leg.goto("/")
    leg.assert_redesign_shell(timeout=120)
    job = _seed(leg)
    leg.record("job", job)
    _fire(leg, job, 4)
    ids = _verdicts(leg, job)
    leg.record("ledger", ids)
    recorder = _Recorder(leg)
    try:
        _run(leg, job, ids, is_head)
    finally:
        time.sleep(1.5)
        recorder.stop()


def _run(leg, job: str, ids: dict, is_head: bool) -> None:
    # Base drops attempts whose owner died, so it lists only the three finished runs.
    _open_routine(leg, job, 5 if is_head else 3)
    time.sleep(3)
    leg.record("row_count", leg.eval(f"{ROWS}.length"))
    leg.record("rows", leg.eval(ROW_TEXT))
    leg.record("filter", bool(leg.eval("!!document.querySelector('button[aria-label=\"Show\"]')")))
    leg.record("result_buttons", leg.eval(f"{ROWS}.filter(r => [...r.querySelectorAll('button')]"
                                          ".some(b => b.innerText.trim() === 'Result')).length"))
    # Owner-scoped: another agent on this machine cannot read this routine's results.
    other = _home(leg) / ".hermes" / "profiles" / "other"
    other.mkdir(parents=True, exist_ok=True)
    config = (_home(leg) / ".hermes" / "config.yaml").read_text(encoding="utf-8-sig")
    (other / "config.yaml").write_text(config, encoding="utf-8")
    leg.record("other_profile_runs", _api(leg, f"/api/cron/jobs/{job}/runs?profile=other"))
    leg.shot("run-history")
    if not is_head:
        leg.record("attempts_after", _attempts(leg, job))
        return

    # Newest first: blank interrupted, transcript interrupted, silent, delivered, not delivered.
    for row in (2, 3, 4):
        _press(leg, _row_button(row, "Result"), f"Result on row {row}")
    leg.record("results", leg.eval(RESULTS))
    leg.shot("run-results")

    _pick_filter(leg, "Not delivered")
    leg.record("not_delivered_rows", leg.eval(f"{ROWS}.length"))
    leg.record("not_delivered", leg.eval(ROW_TEXT))
    if leg.eval(f"({_row_button(0, 'Result')})?.getAttribute('aria-expanded')") != "true":
        _press(leg, _row_button(0, "Result"), "Result on the undelivered run")
    leg.record("not_delivered_result", leg.eval(RESULTS))
    leg.shot("filter-not-delivered")

    _pick_filter(leg, "Interrupted")
    leg.record("interrupted_rows", leg.eval(f"{ROWS}.length"))
    leg.record("interrupted", leg.eval(ROW_TEXT))
    leg.record("interrupted_buttons", leg.eval(f"{ROWS}.map(r => [...r.querySelectorAll('button')]"
                                               ".map(b => b.innerText.trim()))"))
    # Newest first: the attempt that died before any transcript, then the one whose transcript survived.
    # The first says why in place and opens nothing; only the second opens a chat.
    route = leg.eval("location.hash")
    _press(leg, _row_button(0, "View error"), "View error on the attempt with no transcript")
    leg.record("no_transcript_reason", leg.eval("[...document.querySelectorAll('tr.routines-runs-reason')]"
                                                ".map(r => r.innerText.trim())"))
    leg.record("no_transcript_stayed", leg.eval("location.hash") == route)
    leg.shot("filter-interrupted")
    _press(leg, _row_button(1, "View error"), "View error on the interrupted run with a transcript")
    opened = leg.wait_for("(() => { const id = location.hash.slice(2).split('?')[0]; "
                          "return id && !id.startsWith('cron') ? id : null })()", 20, "the run's chat")
    time.sleep(3)
    leg.record("opened_session", opened)
    session_of = _hermes_py(leg, f"""
from hermes_state import SessionDB
db = SessionDB()
row = db._store.sessions.cron_run_identity({opened!r})
print(row.cron_execution_id if row else '')
db.close()
""")
    leg.record("opened_execution", session_of)
    leg.record("opened_transcript", session_of == ids["died"])
    leg.record("transcript_text", leg.eval("document.body.innerText.includes('done')"))
    leg.shot("interrupted-transcript")
    # Neither interrupted attempt is retried: still exactly five attempts.
    time.sleep(3)
    leg.record("attempts_after", _attempts(leg, job))
