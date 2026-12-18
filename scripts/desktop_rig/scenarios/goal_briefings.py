"""Resume a tracked goal's briefing from a chat it links: read one, lose it, resume, hit a locked report.

Each leg makes one real chat against the rig's fake model and links it to two tracked goals, each with
linked reports, using the leg tree's own goal store (what ``hermes goals link`` writes). The goal dossier
must be importable from ``GOAL_SEED_TREE`` (default: this tree). On the head leg the scenario first reads
week 1 through the renderer's own ``openGoalBriefing`` and never confirms it, standing in for a reply the
viewer never showed: week 1 must stay unread. Then it opens week 1 from the Briefings section (marked only
after the viewer confirms), deletes it, presses Resume (the next readable report must open, the viewer must
say so, and only it is marked), then locks the second goal's report and opens it: the failure must show
inline and no read mark may move. The base leg only shows whether a Briefings section exists.

    GOAL_SEED_TREE=<tree with hermes_cli/goals/dossier.py> just desktop-rig shoot \\
        scripts/desktop_rig/scenarios/goal_briefings.py \\
        --expect "base.section_shown=False" --expect "head.section_shown=True" \\
        --expect "head.unshown_read_marks_nothing=True" \\
        --expect "head.first_opened=True" --expect "head.fell_through=True" \\
        --expect "head.only_next_marked=True" --expect "head.locked_error_shown=True" \\
        --expect "head.locked_marks_unchanged=True"

Every step also saves a numbered frame under ``<run>/shots/<leg>-frames/`` for an MP4 of the flow.
"""

import base64
import json
import os
import subprocess
import time
from pathlib import Path

TREE = Path(__file__).resolve().parents[3]
SEED_TREE = Path(os.environ.get("GOAL_SEED_TREE") or TREE)
HASH_ID = "location.hash.slice(2).split('?')[0]"
SECTIONS = "[...document.querySelectorAll('[data-slot=\"status-section\"]')].filter(e => e.innerText.startsWith('Briefings'))"
SECTION_TEXT = f"({SECTIONS}).map(e => e.innerText).join('\\n')"
VIEWER = "document.querySelector('[data-goal-briefing-viewer]')"


def _frame(leg, n=1, gap=0.25):
    folder = leg.out_dir / f"{leg.name}-frames"
    folder.mkdir(exist_ok=True)
    for _ in range(n):
        index = len(list(folder.glob("*.png")))
        data = leg.cdp("Page.captureScreenshot", format="png")["data"]
        (folder / f"{index:04d}.png").write_bytes(base64.b64decode(data))
        time.sleep(gap)


def _home(leg) -> Path:
    return leg.out_dir.parent / "legs" / leg.name / "home"


def _hermes_py(leg, code: str) -> str:
    home = _home(leg)
    env = {"HOME": str(home), "HERMES_HOME": str(home / ".hermes"), "PATH": os.environ.get("PATH", ""),
           "LANG": "C.UTF-8", "TMPDIR": str(leg.out_dir)}
    code = f"import sys; sys.path.insert(0, {str(SEED_TREE)!r})\n" + code
    proc = subprocess.run([str(TREE / "scripts" / "run-in-hermes-env"), "python", "-c", code], cwd=TREE,
                          env=env, capture_output=True, text=True, timeout=180, check=False)
    if proc.returncode:
        raise RuntimeError(f"[{leg.name}] seed failed: {proc.stderr[-2000:]}")
    return proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""


def _replies(leg, sid: str) -> int:
    return int(_hermes_py(leg, f"""
from hermes_state import SessionDB
db = SessionDB()
print(sum(1 for m in db.get_messages({sid!r}) if m.get('role') == 'assistant'))
db.close()
"""))


def _send(leg, text: str) -> None:
    leg.wait_for("!!document.querySelector('[contenteditable=true], textarea')", 30, "composer")
    leg.eval("(() => { const e = document.querySelector('[contenteditable=true]') || document.querySelector('textarea');"
             " e.focus(); return true })()")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.5)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)
    time.sleep(1.5)
    if leg.eval("(document.querySelector('[contenteditable=true]')?.innerText || '').trim().length > 0"):
        leg.click(selector='button[aria-label="Send"]')
    leg.wait_for("(document.querySelector('[contenteditable=true]')?.innerText || '').trim() === ''", 30, "the send")


def _new_chat(leg, token: str) -> str:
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
    _send(leg, token)
    sid = leg.wait_for(f"(() => {{ const id = {HASH_ID}; return id && id.length > 8 ? id : null }})()", 60,
                       f"a chat for {token}")
    deadline = time.time() + 60
    while _replies(leg, sid) < 1 and time.time() < deadline:
        time.sleep(1)
    return sid


def _refocus(leg) -> None:
    leg.eval("window.dispatchEvent(new Event('focus'))")
    time.sleep(1.5)


def _marks(leg, goal: str) -> dict:
    return json.loads(_hermes_py(leg, f"""
import json
from hermes_cli.goals import dossier
print(json.dumps({{r.label: r.opened_at for r in dossier.refs({goal!r}) if r.kind == 'report'}}))
"""))


def _close_viewer(leg) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.wait_for(f"!{VIEWER}", 10, "the viewer closed")
    time.sleep(0.5)


def run(leg):
    is_head = not leg.name.endswith("base")
    token = f"b{int(time.time())}"
    reports = _home(leg) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "launch-week-1.md").write_text("# Launch, week 1\n\nBeta sign-ups opened; 40 testers so far.\n", encoding="utf-8")
    (reports / "launch-week-2.md").write_text("# Launch, week 2\n\nPricing page drafted; two blockers left.\n", encoding="utf-8")
    (reports / "hiring-notes.md").write_text("# Hiring\n\nThree candidates in the final round.\n", encoding="utf-8")
    chat = _new_chat(leg, f"weekly sync {token}")
    goals = json.loads(_hermes_py(leg, f"""
import json
from hermes_state import SessionDB
from hermes_cli.goals import dossier, portfolio
db = SessionDB()
db.set_session_title({chat!r}, 'Weekly sync')
db.close()
launch = portfolio.track('Ship the beta')
hiring = portfolio.track('Hire a designer')
for goal in (launch, hiring):
    portfolio.link_session(goal.id, {chat!r})
dossier.link(launch.id, 'report:{reports / "launch-week-1.md"}')
dossier.link(launch.id, 'report:{reports / "launch-week-2.md"}')
dossier.link(hiring.id, 'report:{reports / "hiring-notes.md"}')
print(json.dumps({{'launch': launch.id, 'hiring': hiring.id}}))
"""))
    leg.record("chat", chat)
    leg.eval(f"location.hash = {json.dumps('#/' + chat + '?profile=default')}")
    leg.wait_for(f"{HASH_ID} === {json.dumps(chat)}", 20, "the chat")
    _refocus(leg)
    if is_head:
        leg.wait_for(f"({SECTIONS}).length === 2", 30, "two Briefings sections")
    else:
        time.sleep(4)
    leg.record("section_shown", bool(leg.eval(f"({SECTIONS}).length > 0")))
    leg.record("section_text", leg.eval(SECTION_TEXT))
    _frame(leg, 4)
    leg.shot("briefings")
    if not is_head:
        return

    # 0. A read the viewer never showed (the reply is taken by the probe, not the section): unread.
    week1 = f"report:{reports / 'launch-week-1.md'}"
    unshown = leg.eval("(async () => { const m = await import('/src/app/chat/composer/status-stack/goal-briefings.ts');"
                       f" const r = await m.openGoalBriefing({json.dumps(chat)}, {json.dumps(goals['launch'])},"
                       f" {json.dumps(week1)}); return r.text }})()")
    time.sleep(2)
    marks = _marks(leg, goals["launch"])
    leg.record("unshown_read_marks", marks)
    leg.record("unshown_read_marks_nothing", "Beta sign-ups" in (unshown or "")
               and all(value is None for value in marks.values()))

    # 1. Read week 1 from the list: the viewer shows it, and only then is it marked read.
    leg.click(selector=f'[data-goal-briefing="report:{reports / "launch-week-1.md"}"]')
    leg.wait_for(f"({VIEWER})?.innerText.includes('Beta sign-ups opened')", 20, "week 1 in the viewer")
    _frame(leg, 4)
    leg.shot("week1-open")
    deadline = time.time() + 15
    while not _marks(leg, goals["launch"]).get("launch-week-1.md") and time.time() < deadline:
        time.sleep(0.5)
    marks = _marks(leg, goals["launch"])
    leg.record("first_opened", bool(marks.get("launch-week-1.md")) and marks.get("launch-week-2.md") is None)
    _close_viewer(leg)

    # 2. Week 1 disappears; Resume still asks for it and the backend opens week 2 instead.
    (reports / "launch-week-1.md").unlink()
    _refocus(leg)
    leg.wait_for(f"({SECTION_TEXT}).includes('Resume launch-week-1.md') && ({SECTION_TEXT}).includes('Unavailable')",
                 20, "week 1 unavailable, resume still pointing at it")
    _frame(leg, 4)
    leg.shot("week1-gone")
    leg.click(selector=f'[data-goal-briefing-resume="{goals["launch"]}"]')
    leg.wait_for(f"({VIEWER})?.innerText.includes('Pricing page drafted')", 20, "week 2 in the viewer")
    leg.record("fell_through", bool(leg.eval(f"({VIEWER})?.innerText.includes('is gone, so the next one')")))
    _frame(leg, 4)
    leg.shot("resume-fell-through")
    deadline = time.time() + 15
    while not _marks(leg, goals["launch"]).get("launch-week-2.md") and time.time() < deadline:
        time.sleep(0.5)
    after = _marks(leg, goals["launch"])
    leg.record("marks_after_resume", after)
    leg.record("only_next_marked", bool(after.get("launch-week-2.md"))
               and after.get("launch-week-1.md") == marks.get("launch-week-1.md"))
    _close_viewer(leg)

    # 3. The hiring report is locked: the open fails inline and no read mark moves anywhere.
    before = {"launch": _marks(leg, goals["launch"]), "hiring": _marks(leg, goals["hiring"])}
    (reports / "hiring-notes.md").chmod(0)
    leg.click(selector=f'[data-goal-briefing="report:{reports / "hiring-notes.md"}"]')
    leg.wait_for(f"!!document.querySelector('[data-goal-briefing-error=\"{goals['hiring']}\"]')", 20, "the open failure")
    leg.record("locked_error_shown", bool(leg.eval(
        f"document.querySelector('[data-goal-briefing-error=\"{goals['hiring']}\"]').innerText"
        ".split('Nothing was marked as read').length === 2")) and not leg.eval(f"!!{VIEWER}"))
    _frame(leg, 4)
    leg.shot("locked-report")
    after = {"launch": _marks(leg, goals["launch"]), "hiring": _marks(leg, goals["hiring"])}
    leg.record("locked_marks_unchanged", after == before and after["hiring"].get("hiring-notes.md") is None)
    (reports / "hiring-notes.md").chmod(0o644)
