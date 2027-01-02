"""Subagents at work in a chat, recorded: each one's name, live line and latest step, a helper branching off the
agent that started it, a failed one, and the results that stay when all are done.

    just desktop-rig shoot scripts/desktop_rig/scenarios/delegate_live_trace.py \\
        --expect "head.helper_steps=5" --expect "head.drawn=True" --expect "head.rows_end=6"

The turn's text and every goal are plain sentences; what the fake model does for each is kept in the run's
``steps.json``. ``TRACE_THEME=light`` shoots light mode, ``TRACE_WIDTH`` another window width. ``timeline`` keeps what
the rows said over time; ``helper_steps`` counts the helper's own tool calls that reached this window; ``card`` counts
the frames in which the chat's line was gone or redrawn once it had shown up, and its largest jump. ``TRACE_CONTROLS=1`` also
steers a subagent and a helper, folds the list, closes the panel, opens a subagent's chat and reloads the app.
"""

import json
import os
import re
import shutil
import sqlite3
import subprocess
import time

CARD = "[data-delegate-card]"
EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
FIRST, SECOND = "Skip the slow browser tests", "Only list what users can see"
PROMPT = "Get the release ready. Split it between a few agents."


def _look(path):
    return "call read_file " + json.dumps({"path": path})


def _steps(*steps):
    return " | ".join(steps)


def _script(workdir):
    find = "call search_files " + json.dumps({"pattern": "TODO", "path": workdir})
    write = "call write_file " + json.dumps({"path": f"{workdir}/notes.md", "content": "Draft notes\n"})
    readme = _look(f"{workdir}/README.md")
    goals = {
        "Run the full test suite": _steps("> " + readme, "> sleep 6 && echo ok", "> sleep 3 && echo ok", "> sleep 9 && echo ok",
                                          "> sleep 4 && echo ok", "> sleep 7 && echo ok", "All 412 tests pass."),
        "Write the release notes": _steps("> " + readme, "> " + find, "> sleep 2 && git --version",
                                          "> call delegate_task " + json.dumps({"tasks": [{"goal": "List what changed since the last release"}]}),
                                          "> sleep 24", "> " + write, "> " + readme, "Notes written, 14 changes in four groups."),
        "List what changed since the last release": _steps("> " + find, "> sleep 3 && git --version", "> " + readme,
                                                          "> sleep 4 && echo ok", "> " + find, "14 changes, 3 of them visible to users."),
        "Check every link in the docs": _steps("> " + find, "> " + readme, "> " + find, "> sleep 2 && echo ok", "> " + readme,
                                               "> sleep 3 && echo ok", "Two dead links, both fixed."),
        "Measure the app's start time": _steps("> sleep 2 && echo ok", "> sleep 12 && echo ok", "> refuse"),
        "Look for secrets in the code": _steps("> " + find, "> sleep 30 && echo ok", "No secrets found."),
    }
    tasks = [{"goal": goal} for goal in goals if goal != "List what changed since the last release"]
    return {**goals, PROMPT: _steps("I'll split this five ways. > call delegate_task " + json.dumps({"tasks": tasks}),
                                    "Five agents are on it.")}


READ = f"""(async () => {{
  const cards = [...document.querySelectorAll('{CARD}')];
  const card = cards.find(c => c.querySelector('[data-task-id]')) ?? cards.at(-1);
  const {{ $subagentsBySession, $settledSubagentsBySession }} = await import('/src/store/subagents.ts');
  const all = [...Object.values($subagentsBySession.get()).flat(), ...Object.values($settledSubagentsBySession.get()).flat()];
  const helper = all.find(i => i.goal.startsWith('List what changed'));
  const canvas = card && card.querySelector('canvas');
  const pixels = canvas && canvas.width ? canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data : [];
  return {{
    rows: card ? [...card.querySelectorAll('[data-slot="aui_work-task"]')].map(r => r.innerText.replace(/\\s+/g, ' ').trim()) : null,
    live: all.filter(i => i.status === 'running' || i.status === 'queued').length,
    helperSteps: helper ? (helper.steps ? helper.steps.length : helper.stream.filter(e => e.kind === 'tool').length) : 0,
    drawn: pixels.some(v => v > 0)
  }};
}})()"""


# Every frame: is the card there, is it the same element, and where does it stand?
WATCH = """(() => {
  const w = window.rigCard = {gone: 0, redrawn: 0, jump: 0, seen: 0, moves: []};
  let last = null, top = 0, t0 = 0;
  const tick = () => {
    const card = document.querySelector('[data-slot="aui_thread-viewport"] [data-delegate-card]');
    if (card) {
      const y = card.getBoundingClientRect().top;
      t0 = t0 || performance.now();
      const by = last ? Math.round(y - top) : 0;
      if (w.seen && card !== last) w.redrawn += 1;
      if (by || (w.seen && card !== last)) w.moves.push([Math.round(performance.now() - t0), by, card !== last]);
      w.jump = Math.max(w.jump, Math.abs(by));
      w.seen += 1; last = card; top = y;
    } else if (w.seen) w.gone += 1;
    requestAnimationFrame(tick);
  };
  tick();
  return true;
})()"""


def _expand(leg):
    """Where a background fan-out still folds into the turn's "Worked for" line (older checkouts): open that."""
    if leg.eval("""(() => {
      if (document.querySelector('[data-delegate-card]')) return false;
      const toggle = [...document.querySelectorAll('[data-slot="disclosure-row-toggle"]')]
        .find(e => /^Worked for/.test((e.innerText || '').trim()) && e.getAttribute('aria-expanded') === 'false');
      if (!toggle) return false;
      toggle.setAttribute('data-rig-expand', '');
      return true;
    })()"""):
        try:
            leg.click(selector="[data-rig-expand]", timeout=2)
        except TimeoutError:
            pass  # the turn settled and redrew its line in between; the next poll finds the new one


LINE = '[data-slot="aui_thread-viewport"] [data-delegate-card] [data-slot="disclosure-row-toggle"]'


def _show(leg):
    """Click the chat's line; the rows the side panel then lists."""
    leg.shot("chat-line")
    leg.click(selector=LINE, timeout=5)
    leg.hold(1)
    return leg.eval("document.querySelectorAll('.portal-overview [data-task-id]').length")


def _hide(leg):
    """Click the line again: the panel goes away and the chat still holds its one line."""
    leg.click(selector=LINE, timeout=5)
    leg.hold(1)
    state = leg.eval(f"[document.querySelectorAll('[data-task-id]').length, document.querySelectorAll('{LINE}').length]")
    leg.shot("panel-away")
    leg.click(selector=LINE, timeout=5)
    return state


def _row(leg, goal, inner):
    """Mark `inner` of the row that starts with `goal`, and click it."""
    found = leg.eval(f"""(() => {{
      document.querySelectorAll('[data-rig-click]').forEach(e => e.removeAttribute('data-rig-click'));
      const row = [...document.querySelectorAll('[data-task-id]')].find(r => r.innerText.trim().startsWith({json.dumps(goal)}));
      const target = row && {inner};
      if (target) target.setAttribute('data-rig-click', '');
      return !!target;
    }})()""")
    if found:
        leg.click(selector="[data-rig-click]", timeout=5)
    return found


TOGGLE = "row.querySelector('[data-slot=\"disclosure-row-toggle\"]')"


def _steer(leg, goal, text, shot):
    """Open a working row, send it an instruction, and say what the row answered."""
    if not _row(leg, goal, TOGGLE):
        return "no row"
    leg.hold(0.6)
    if not _row(leg, goal, "row.querySelector('input')"):
        return "no controls"
    leg.cdp("Input.insertText", text=text)
    leg.hold(0.4)
    leg.shot(f"{shot}-typed")
    _row(leg, goal, "[...row.querySelectorAll('button')].find(b => b.innerText.trim() === 'Steer')")
    leg.hold(1.2)
    answer = leg.eval(f"""[...document.querySelectorAll('[data-task-id]')]
      .find(r => r.innerText.trim().startsWith({json.dumps(goal)}))?.querySelector('form p')?.innerText ?? null""")
    _row(leg, goal, TOGGLE)
    return answer


def _fold(leg):
    """Fold the card with its title and bring it back; the rows drawn while folded."""
    title = '[data-slot="delegate-card-title"] [data-slot="disclosure-row-toggle"]'
    leg.click(selector=title, timeout=5)
    leg.hold(0.8)
    rows = leg.eval("document.querySelectorAll('[data-task-id]').length")
    leg.shot("trace-folded")
    leg.click(selector=title, timeout=5)
    return rows


def _delivered(leg, text):
    """How many stored messages of other sessions than this chat carry the instruction."""
    path = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "state.db"
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        return db.execute("SELECT COUNT(*) FROM messages WHERE content LIKE ?", (f"%{text}%",)).fetchone()[0]


def _start(leg):
    root = leg.out_dir.parent
    workdir = root / f"project-{leg.name}"
    workdir.mkdir(exist_ok=True)
    (workdir / "README.md").write_text("# Sample\n\nTODO: write this\n", encoding="utf-8")
    (root / "steps.json").write_text(json.dumps(_script(str(workdir))), encoding="utf-8")
    config = root / "legs" / leg.name / "home" / ".hermes" / "config.yaml"
    text = config.read_text(encoding="utf-8-sig")
    if not re.search(r"^delegation:", text, re.MULTILINE):
        config.write_text(text + "\ndelegation:\n  max_spawn_depth: 2\n  max_concurrent_children: 8\n", encoding="utf-8")
    if os.environ.get("TRACE_THEME"):
        leg.cdp("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": os.environ["TRACE_THEME"]}])
    if os.environ.get("TRACE_WIDTH"):
        leg.cdp("Emulation.setDeviceMetricsOverride", width=int(os.environ["TRACE_WIDTH"]), height=900,
                deviceScaleFactor=1, mobile=False)
    leg.goto("/")
    leg.hold(1.5)
    leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text=PROMPT)
    leg.hold(0.5)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13,
                **({"text": "\r"} if kind == "keyDown" else {}))


def _watch(leg):
    timeline, started, shots, seen = [], time.monotonic(), {13: "working", 33: "midway"}, False
    missing = 0
    actions = {} if os.environ.get("TRACE_LIST_IN_CHAT") else {5: ("panel_rows", lambda: _show(leg))}
    actions |= {
        13: ("steer_helper", lambda: _steer(leg, "List what changed", SECOND, "steer-helper")),
        19: ("steer", lambda: _steer(leg, "Run the full test suite", FIRST, "steer")),
        25: ("rows_while_folded", lambda: _fold(leg)),
        29: ("panel_away", lambda: _hide(leg)),
    } if os.environ.get("TRACE_CONTROLS") else {}
    while time.monotonic() - started < 200:
        now = leg.eval(READ) or {}
        missing = missing + 1 if seen and not now.get("rows") else 0
        if missing > 6 and not leg.eval(f"!!document.querySelector('{LINE}')"):  # gone for good, not just redrawn
            _expand(leg)
        seen = seen or bool(now.get("live"))
        elapsed = time.monotonic() - started
        if not timeline or now.get("rows") != timeline[-1]["rows"]:
            timeline.append({"t": round(elapsed, 1), "rows": now.get("rows")})
        for at in [at for at in shots if elapsed > at]:
            leg.shot(f"trace-{shots.pop(at)}")
        for at in [at for at in actions if elapsed > at]:
            key, act = actions.pop(at)
            leg.record(key, act())
        if seen and not now.get("live"):
            break
        leg.hold(0.25)
    leg.hold(8)
    _expand(leg)
    leg.hold(1)
    last = leg.eval(READ) or {}
    leg.shot("trace-finished")
    leg.record("rows_end", len(last.get("rows") or []))
    leg.record("rows", last.get("rows"))
    leg.record("drawn", bool(last.get("drawn")))
    leg.record("helper_steps", last.get("helperSteps"))
    leg.record("timeline", timeline)
    leg.record("card", leg.eval("window.rigCard"))
    if os.environ.get("TRACE_CONTROLS"):
        leg.record("delivered", [_delivered(leg, FIRST), _delivered(leg, SECOND)])


def _after(leg):
    """Open a subagent's chat from its row, then reload the app: what the chat still shows."""
    goal = "Check every link in the docs"
    _row(leg, goal, TOGGLE)
    leg.hold(0.6)
    leg.shot("row-open")
    before = len(leg.cdp("Target.getTargets")["targetInfos"])
    leg.record("open_chat_button", _row(leg, goal, "[...row.querySelectorAll('button')].find(b => b.innerText.trim() === 'Open chat')"))
    leg.hold(3)
    leg.record("windows_opened", len(leg.cdp("Target.getTargets")["targetInfos"]) - before)
    leg.cdp("Page.reload")
    leg.hold(8)
    leg.record("after_reload", leg.eval("[...document.querySelectorAll('[data-delegate-card]')].map(e => e.innerText)"))
    leg.shot("reloaded")


def run(leg):
    leg.assert_redesign_shell(timeout=300)
    frames = leg.out_dir.parent / "video" / leg.name
    shutil.rmtree(frames, ignore_errors=True)
    _start(leg)
    leg.eval(WATCH)
    leg.start_video(frames)
    try:
        _watch(leg)
    finally:
        concat = leg.stop_video()
    if os.environ.get("TRACE_CONTROLS"):
        _after(leg)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        out = leg.out_dir.parent / "video" / f"{leg.name}-trace.mp4"
        subprocess.run([ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat), "-vf",
                        "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "18",
                        str(out)], check=True, timeout=600)
        leg.record("video", str(out))
