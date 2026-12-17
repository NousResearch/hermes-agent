"""A delegate_task fan-out in a chat, recorded: the card's rows and its done / running / waiting line, from dispatch
through the last child, plus whether the backend accepted the call at all.

The rig's fake model answers a ``RIGFANOUT <n>`` turn with one ``delegate_task`` call of ``n`` tasks and makes each
child take ``RIG_CHILD_SECONDS`` (fake_provider.py). ``FANOUT_TASKS`` (default 9) sets ``n``. Legs named in
``WAVE_LEGS`` (comma list) first get ``delegation: {max_concurrent_children: 2, max_tasks_per_call: n}`` in their
home config, so a build with rolling waves runs the fan-out two at a time and an older build refuses the oversized
list (``Too many tasks``); other legs keep the seeded defaults. Give every leg the same input to compare them:

    WAVE_LEGS=main,head just desktop-rig shoot scripts/desktop_rig/scenarios/delegate_fanout_progress.py \\
        --expect "head.peak_running=2" --expect "head.progress_finished=9 of 9 done" \\
        --expect "head.progress_end=9 of 9 done" --expect "head.violations=[]" --expect "main.rejected=True"

A background fan-out ends the parent turn at once and folds the card into the turn's "Worked for" summary; the
scenario opens it with a real click (``expand_clicks``). It watches the card ``FANOUT_POST_FINISH_S`` (default 10)
seconds past the last child, so ``progress_end`` is what the card reads once the completion turn has landed.

Each poll keeps three readings side by side in ``timeline``: the card's progress line and each row's glyph label
(DOM), and the subagent store's per-child status for this run's chat (the renderer's own module instance). The
backend verdict is the chat's ``delegate_task`` tool row in the leg's ``state.db`` (read-only), found by a per-run
token in the user turn. The whole run is recorded with the renderer's screencast into ``<run>/video/<leg>/`` and
encoded to ``<run>/video/<leg>-fanout.mp4`` when ffmpeg is on PATH. Every leg shoots ``fanout-dispatched`` (card
first drawn) and ``fanout-settled``; a leg that shows them also shoots ``fanout-waiting`` (first waiting line) and
``fanout-mid-run`` (first done + running + waiting line).
"""

import json
import os
import re
import shutil
import sqlite3
import subprocess
import time

from hermes_cli.sqlite_safe_read import connect_tracked

CARD = "[data-delegate-card]"
PROGRESS = '[data-slot="delegate-progress"]'
EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
LINE = re.compile(r"^(\d+) of (\d+) done(?: · (\d+) running)?(?: · (\d+) waiting)?$")
LAST_CARD = f"[...document.querySelectorAll('{CARD}')].pop()"
POST_FINISH_S = float(os.environ.get("FANOUT_POST_FINISH_S", "10"))  # watch the card this long after it finishes
# Last card in the chat: this run's fan-out, never one an earlier shoot left on the landing chat.
DOM = f"""(() => {{
  const card = {LAST_CARD};
  if (!card) return null;
  const line = card.querySelector('{PROGRESS}');
  const rows = [...card.children].filter(e => e !== line).map(r => {{
    const glyph = r.querySelector('[data-conversation-scaffold] > span');
    const mark = glyph && glyph.querySelector('[aria-label]');
    return mark ? mark.getAttribute('aria-label') : (glyph && glyph.querySelector('[aria-hidden]') ? 'parked' : '?');
  }});
  return {{ progress: line ? line.innerText.trim() : null, rows }};
}})()"""
STORE = """(async () => {
  const { $subagentsBySession } = await import('/src/store/subagents.ts');
  return Object.fromEntries(Object.entries($subagentsBySession.get()).map(([k, v]) => [k, v.map(i => i.status)]));
})()"""


def _home(leg):
    return leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"


def _configure(leg, tasks: int) -> bool:
    if leg.name not in {n.strip() for n in os.environ.get("WAVE_LEGS", "").split(",") if n.strip()}:
        return False
    path = _home(leg) / "config.yaml"
    text = path.read_text(encoding="utf-8-sig")  # accept a BOM a hand edit left; written back as plain utf-8
    if "\ndelegation:" not in f"\n{text}":  # the seed writes no delegation section; a re-shoot keeps the first
        path.write_text(f"{text.rstrip()}\ndelegation:\n  max_concurrent_children: 2\n  max_tasks_per_call: {tasks}\n",
                        encoding="utf-8")
    return True


def _send(leg, text: str) -> None:
    leg.goto("/")
    leg.hold(1.5)
    leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text=text)
    leg.hold(0.5)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13,
                **({"text": "\r"} if kind == "keyDown" else {}))


def _expand(leg) -> bool:
    """Open this chat's first "Worked for" run summary when it folded the card away, the way a user does: a real
    click on its toggle. A background fan-out ends the parent turn at once, so the turn's tools (the card with
    them) collapse into that summary while the children are still running. True when it clicked."""
    tagged = leg.eval("""(() => {
      if (document.querySelector('[data-delegate-card]')) return false;
      const toggle = [...document.querySelectorAll('[data-slot="disclosure-row-toggle"]')]
        .find(e => /^Worked for/.test((e.innerText || '').trim()));
      if (!toggle || toggle.getAttribute('aria-expanded') !== 'false') return false;
      document.querySelectorAll('[data-rig-expand]').forEach(e => e.removeAttribute('data-rig-expand'));
      toggle.setAttribute('data-rig-expand', '');
      toggle.scrollIntoView({block: 'center'});
      return true;
    })()""")
    if tagged:
        leg.click(selector="[data-rig-expand]", timeout=10)
    return bool(tagged)


def _shot(leg, name: str) -> None:
    leg.eval(f"{LAST_CARD}?.scrollIntoView({{block: 'center'}})")
    leg.shot(name)


def _tool_result(leg, token: str) -> str | None:
    """The newest tool row of the chat whose user turn carries *token* (leg state.db, read-only)."""
    db = _home(leg) / "state.db"
    if not db.exists():
        return None
    con = connect_tracked(f"file:{db}?mode=ro", tracking_path=db, uri=True, timeout=2)
    try:
        row = con.execute("SELECT session_id FROM messages WHERE role='user' AND content LIKE ? "
                          "ORDER BY id DESC LIMIT 1", (f"%{token}%",)).fetchone()
        if not row:
            return None
        hit = con.execute("SELECT content FROM messages WHERE session_id=? AND role='tool' ORDER BY id DESC LIMIT 1",
                          (row[0],)).fetchone()
        return hit[0] if hit else None
    except sqlite3.Error:
        return None
    finally:
        con.close()


def _encode(leg, concat) -> str | None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    out = leg.out_dir.parent / "video" / f"{leg.name}-fanout.mp4"
    subprocess.run([ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat), "-vf",
                    "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                    "-crf", "18", str(out)], check=True, timeout=600)
    return str(out)


def run(leg):
    tasks = int(os.environ.get("FANOUT_TASKS", "9"))
    leg.record("waves_config", _configure(leg, tasks))
    leg.assert_redesign_shell(timeout=120)
    frames = leg.out_dir.parent / "video" / leg.name
    shutil.rmtree(frames, ignore_errors=True)
    leg.start_video(frames)
    try:
        _drive(leg, tasks)
        leg.hold(1.0)
    finally:
        concat = leg.stop_video()  # always, so a failed drive never leaves the screencast running
    count = len(list(frames.glob("f*.png")))
    leg.record("video_frames", count)
    if count == 0:
        raise RuntimeError(f"[{leg.name}] the screencast produced no frames")
    leg.record("video", _encode(leg, concat))


def _await_dispatch(leg, token):
    # A build that refuses the list draws no card (its tool row carries the error), so wait for either the card
    # or the backend's tool row, whichever lands first.
    result, deadline = None, time.monotonic() + 90
    while not leg.eval(f"!!{LAST_CARD}") and (result := _tool_result(leg, token)) is None:
        if time.monotonic() > deadline:
            raise TimeoutError(f"[{leg.name}] neither a delegate card nor a tool result after 90s")
        leg.hold(0.3)
    leg.record("card_drawn", bool(leg.eval(f"!!{LAST_CARD}")))
    leg.hold(1.0)  # let a refused call's tool row and reply render before the shot
    _shot(leg, "fanout-dispatched")
    return result


def _drive(leg, tasks: int) -> None:
    token = f"r{int(time.time())}"
    before = set((leg.eval(STORE) or {}).keys())
    _send(leg, f"RIGFANOUT {tasks} {token} summarize every section of the report")
    result = _await_dispatch(leg, token)

    timeline, seen, violations = [], set(), []
    peak = {"running": 0, "waiting": 0, "store_running": 0, "store_queued": 0}
    last_done, settled_at, finished_at, store_over_at, store_seen = -1, None, None, None, False
    started = time.monotonic()
    expand_clicks = 0
    while time.monotonic() < started + 300:
        if _expand(leg):
            expand_clicks += 1
            leg.hold(0.4)
        dom = leg.eval(DOM) or {}
        store = next((v for k, v in (leg.eval(STORE) or {}).items() if k not in before), [])
        line = dom.get("progress")
        m = LINE.match(line or "")
        sample = {"t": round(time.monotonic() - started, 2), "progress": line, "rows": dom.get("rows"),
                  "store": {s: store.count(s) for s in sorted(set(store))}}
        if not timeline or {k: v for k, v in sample.items() if k != "t"} != \
                {k: v for k, v in timeline[-1].items() if k != "t"}:
            timeline.append(sample)
        if m:
            done, total, running, waiting = int(m[1]), int(m[2]), int(m[3] or 0), int(m[4] or 0)
            peak["running"], peak["waiting"] = max(peak["running"], running), max(peak["waiting"], waiting)
            if running > 2:
                violations.append(f"{sample['t']}s over the window: {line}")
            if total != tasks or done + running + waiting != total:
                violations.append(f"{sample['t']}s counts do not add up: {line}")
            if done < last_done:
                violations.append(f"{sample['t']}s done went back {last_done} -> {done}")
            last_done = done
            if "waiting" not in seen and waiting > 0 and running > 0:
                seen.add("waiting")
                leg.record("progress_waiting", line)
                _shot(leg, "fanout-waiting")
            if "mid" not in seen and done > 0 and running > 0 and waiting > 0:
                seen.add("mid")
                leg.record("progress_mid", line)
                _shot(leg, "fanout-mid-run")
        peak["store_running"] = max(peak["store_running"], store.count("running"))
        peak["store_queued"] = max(peak["store_queued"], store.count("queued"))
        if result is None:
            result = _tool_result(leg, token)
        live = [r for r in dom.get("rows") or [] if r == "Running"]
        if m and int(m[1]) == tasks and not live and finished_at is None:
            finished_at = time.monotonic()
            leg.record("progress_finished", line)
            _shot(leg, "fanout-finished")
        # The store's view of the end: every child terminal, or this chat's children pruned once the completion
        # turn landed. Either way the fan-out is over, whatever the card says.
        store_seen = store_seen or bool(store)
        if store_over_at is None and store_seen and (not store or sum(store.count(s) for s in (
                "completed", "failed", "interrupted")) == tasks):
            store_over_at = time.monotonic()
            leg.record("store_over_progress", line)
        if finished_at is None and store_over_at is not None and time.monotonic() - store_over_at > POST_FINISH_S:
            leg.record("progress_finished", None)  # the card never read finished in this window
            break
        if finished_at is not None:
            # Keep watching after the last child: the completion turn lands next, and the card must still read
            # finished once it has (a card that falls back to waiting is the bug this window catches).
            if time.monotonic() - finished_at > POST_FINISH_S:
                settled_at = time.monotonic()
                break
        elif result is not None and not live and not m and not dom.get("rows"):
            settled_at = settled_at or time.monotonic()  # a refused call: no card rows will ever run
            if time.monotonic() - settled_at > 2.0:
                break
        else:
            settled_at = None
        leg.hold(0.3)

    last = timeline[-1] if timeline else {}
    rejected = bool(result and "Too many tasks" in result)
    leg.record("rejected", rejected)
    if rejected:
        try:
            leg.record("rejection", json.loads(result).get("error"))
        except (ValueError, AttributeError):
            leg.record("rejection", result[:300])
    leg.record("ui_shows_too_many", bool(leg.eval("document.body.innerText.includes('Too many tasks')")))
    leg.record("expand_clicks", expand_clicks)
    leg.record("settled", settled_at is not None)
    leg.record("seconds", round(time.monotonic() - started, 1))
    leg.record("peak_running", peak["running"])
    leg.record("peak_waiting", peak["waiting"])
    leg.record("store_peak_running", peak["store_running"])
    leg.record("store_peak_queued", peak["store_queued"])
    leg.record("store_end", last.get("store"))
    leg.record("rows", len(last.get("rows") or []))
    leg.record("row_marks_end", last.get("rows"))
    leg.record("progress_end", last.get("progress"))
    leg.record("violations", violations)
    leg.record("timeline", timeline)
    leg.hold(1.0)
    _shot(leg, "fanout-settled")
