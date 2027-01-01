"""Subagents at work in a chat, recorded: each one's name, live line and latest step, a helper branching off the
agent that started it, a failed one, and the results that stay when all are done.

    just desktop-rig shoot scripts/desktop_rig/scenarios/delegate_live_trace.py \\
        --expect "head.helper_steps=5" --expect "head.drawn=True" --expect "head.rows_end=6"

The turn's text and every goal are plain sentences; what the fake model does for each is kept in the run's
``steps.json``. ``TRACE_THEME=light`` shoots light mode, ``TRACE_WIDTH`` another window width. ``timeline`` keeps what
the rows said over time; ``helper_steps`` counts the helper's own tool calls that reached this window.
"""

import json
import os
import re
import shutil
import subprocess
import time

CARD = "[data-delegate-card]"
EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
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
  const card = [...document.querySelectorAll('{CARD}')].pop();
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


def _expand(leg):
    """A background fan-out ends the turn at once, which folds the card into its "Worked for" line: open that."""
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
    timeline, started, shots, seen = [], time.monotonic(), {12: "working", 30: "midway"}, False
    while time.monotonic() - started < 200:
        _expand(leg)
        now = leg.eval(READ) or {}
        seen = seen or bool(now.get("live"))
        elapsed = time.monotonic() - started
        if not timeline or now.get("rows") != timeline[-1]["rows"]:
            timeline.append({"t": round(elapsed, 1), "rows": now.get("rows")})
        for at in [at for at in shots if elapsed > at]:
            leg.shot(f"trace-{shots.pop(at)}")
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


def run(leg):
    leg.assert_redesign_shell(timeout=120)
    frames = leg.out_dir.parent / "video" / leg.name
    shutil.rmtree(frames, ignore_errors=True)
    _start(leg)
    leg.start_video(frames)
    try:
        _watch(leg)
    finally:
        concat = leg.stop_video()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        out = leg.out_dir.parent / "video" / f"{leg.name}-trace.mp4"
        subprocess.run([ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat), "-vf",
                        "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "18",
                        str(out)], check=True, timeout=600)
        leg.record("video", str(out))
