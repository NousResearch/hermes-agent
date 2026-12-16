"""The empty chat's suggestion cards: three of five, a dismissal revealing the next, and a one-off
step opened as an editable draft that a double click opens once and clearing cancels.

Each leg's own store (``<home>/cron/suggestions.json``) is seeded with five pending offers: the
curated starter automations plus one step tied to a goal. The scenario shoots the landing, opens
"Show all", dismisses one, double-clicks the step's Open draft with the real mouse, edits the draft,
then clears the message box, reading the store, the job list, the session/message counts and the
loopback model's request log back after each move. ``SUGGESTION_OFFERS_VIDEO=<dir>`` also records
the whole take as screencast frames (``<dir>/<leg>/frames.ffconcat``):

    just desktop-rig shoot scripts/desktop_rig/scenarios/suggestion_offers.py \\
        --expect "head.cards=3" --expect "head.draft_copies=1" --expect "head.jobs_after=0" \\
        --expect "head.sessions_unchanged=True"
"""

import json
import os
import sqlite3
import time
from pathlib import Path

ROWS = "[...document.querySelectorAll('[data-slot=\"suggestion-offers\"] li')]"
TITLES = f"{ROWS}.map(li => li.querySelector('.discovery-welcome-place-name').innerText)"
COMPOSER = "document.querySelector('[contenteditable=true]')"
EDIT = " Include a rain jacket."
DRAFT = "Make me a packing list for my trip to Lisbon from 3 to 7 June. Account for the weather there."

OFFERS = [
    {"id": "pack-lisbon", "kind": "step", "title": "Plan what to pack", "source": "catalog",
     "description": "A one-off packing list for your next trip.", "draft": DRAFT,
     "dedup_key": "catalog:packing-list", "goal": {"title": "Lisbon trip"}},
    {"id": "daily", "kind": "job", "title": "Daily briefing", "source": "catalog", "description": "",
     "dedup_key": "catalog:daily-briefing",
     "job_spec": {"prompt": "Morning briefing.", "schedule": "0 8 * * *", "name": "Daily briefing"}},
    {"id": "weekly", "kind": "job", "title": "Weekly review", "source": "catalog", "description": "",
     "dedup_key": "catalog:weekly-review",
     "job_spec": {"prompt": "Weekly review.", "schedule": "0 18 * * 0", "name": "Weekly review"}},
    {"id": "mail", "kind": "job", "title": "Important-mail monitor", "source": "catalog", "description": "",
     "dedup_key": "catalog:important-mail-monitor",
     "job_spec": {"prompt": "Check mail.", "schedule": "every 30m", "name": "Important-mail monitor"}},
    {"id": "workday", "kind": "job", "title": "Workday start reminder", "source": "catalog", "description": "",
     "dedup_key": "catalog:standup-reminder",
     "job_spec": {"prompt": "Start of day.", "schedule": "0 9 * * 1-5", "name": "Workday start reminder"}},
]


def _home(leg):
    return leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"


def _seed(leg) -> None:
    cron = _home(leg) / "cron"
    cron.mkdir(parents=True, exist_ok=True)
    rows = [{**o, "status": "pending", "created_at": "2026-12-15T09:00:00"} for o in OFFERS]
    (cron / "suggestions.json").write_text(json.dumps({"suggestions": rows, "updated_at": "2026-12-15T09:00:00"}), encoding="utf-8")
    (cron / "jobs.json").unlink(missing_ok=True)


def _store(leg) -> dict:
    data = json.loads((_home(leg) / "cron" / "suggestions.json").read_text(encoding="utf-8-sig"))
    return {row["id"]: row["status"] for row in data["suggestions"]}


def _jobs(leg) -> int:
    path = _home(leg) / "cron" / "jobs.json"
    return len(json.loads(path.read_text(encoding="utf-8-sig")).get("jobs", [])) if path.exists() else 0


def _db(leg) -> dict:
    """Sessions and messages in the leg's state.db: an opened or edited draft writes neither."""
    db = _home(leg) / "state.db"
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10) as conn:  # health: allow HX015 -- rig leg scratch home, read-only
        return {table: conn.execute(f"select count(*) from {table}").fetchone()[0] for table in ("sessions", "messages")}


def _model_calls(leg) -> int:
    """Requests the run's loopback model received (every leg shares the one log)."""
    path = leg.out_dir.parent / "requests.jsonl"
    return len(path.read_text(encoding="utf-8-sig").splitlines()) if path.exists() else 0


def _double_click(leg, title: str, label: str) -> None:
    """A real mouse double click (two presses, the second with clickCount 2) on a row's button."""
    point = leg.eval(f"""(() => {{
      const li = {ROWS}.find(li => li.innerText.includes({json.dumps(title)}));
      const b = [...li.querySelectorAll('button')].find(b => b.innerText.trim() === {json.dumps(label)});
      const r = b.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()""")
    leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=point[0], y=point[1])
    for count in (1, 2):
        for kind in ("mousePressed", "mouseReleased"):
            leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=count)


def _click_in_row(leg, title: str, label: str, times: int = 1) -> None:
    leg.eval(f"""(() => {{
      const li = {ROWS}.find(li => li.innerText.includes({json.dumps(title)}));
      const b = [...li.querySelectorAll('button')].find(b => b.innerText.trim() === {json.dumps(label)});
      for (let i = 0; i < {times}; i++) b.click();
      return true }})()""")


def _reload(leg) -> None:
    """Open the app on the seeded store: the landing read its list when the leg started."""
    leg.eval("window.__offersReload = 1")
    leg.cdp("Page.reload")
    for _ in range(60):
        try:
            if not leg.eval("window.__offersReload === 1"):
                break
        except RuntimeError:
            pass
        time.sleep(0.5)


def run(leg):
    video = os.environ.get("SUGGESTION_OFFERS_VIDEO")
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg)
    finally:
        if video:
            leg.record("video_frames", str(leg.stop_video()))


def _pause(leg, seconds: float) -> None:
    (leg.hold if getattr(leg, "_frames", None) is not None else time.sleep)(seconds)


def _drive(leg):
    _seed(leg)
    _reload(leg)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell(timeout=120)
    time.sleep(6)  # the list request and the boot splash both settle
    cards = leg.eval(f"{ROWS}.length")
    leg.record("cards", cards)
    leg.record("titles", leg.eval(TITLES))
    leg.shot("landing")
    if not cards:
        return

    leg.click(leg.eval("[...document.querySelectorAll('button')].find(b => /^Show all/.test(b.innerText)).innerText"))
    leg.wait_for(f"{ROWS}.length === 5", 10, "every offer")
    leg.record("all_titles", leg.eval(TITLES))
    leg.shot("show-all")
    leg.click("Show fewer")
    leg.wait_for(f"{ROWS}.length === 3", 10, "three again")

    _click_in_row(leg, "Daily briefing", "Dismiss")
    leg.wait_for(f"!{TITLES}.includes('Daily briefing')", 10, "the dismissed offer to leave")
    leg.wait_for(f"{ROWS}.length === 3", 10, "the next offer to take its place")
    leg.record("after_dismiss", leg.eval(TITLES))
    for _ in range(20):  # the card leaves at once; the store write follows
        if _store(leg)["daily"] == "dismissed":
            break
        time.sleep(0.5)
    leg.record("store_after_dismiss", _store(leg))
    leg.shot("dismissed")

    db_before, calls_before = _db(leg), _model_calls(leg)
    leg.record("db_before", db_before)
    _double_click(leg, "Plan what to pack", "Open draft")
    leg.wait_for(f"({COMPOSER}?.innerText ?? '').includes('packing list')", 15, "the draft in the composer")
    _pause(leg, 2)
    text = leg.eval(f"{COMPOSER}.innerText")
    leg.record("draft_copies", text.count("packing list"))
    leg.record("status_line", leg.eval("document.querySelector('[data-slot=\"suggestion-offers\"] [role=status]')?.innerText ?? null"))
    leg.record("store_after_open", _store(leg))
    leg.record("jobs_after_open", _jobs(leg))
    leg.shot("draft-open")

    leg.eval(f"""(() => {{ const c = {COMPOSER}; c.focus(); const s = getSelection(); s.selectAllChildren(c);
      s.collapseToEnd(); return true }})()""")
    leg.cdp("Input.insertText", text=EDIT)
    leg.wait_for(f"({COMPOSER}?.innerText ?? '').includes('rain jacket')", 10, "the edit in the composer")
    _pause(leg, 2)
    leg.record("draft_edited", "rain jacket" in leg.eval(f"{COMPOSER}.innerText"))
    leg.record("db_after_edit", _db(leg))
    leg.record("model_calls_after_edit", _model_calls(leg) - calls_before)
    leg.shot("draft-edited")

    leg.eval(f"(() => {{ {COMPOSER}.focus(); document.execCommand('selectAll'); return true }})()")
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Backspace", code="Backspace", windowsVirtualKeyCode=8)
    leg.wait_for(f"({COMPOSER}?.innerText ?? '').trim() === ''", 10, "an empty composer")
    _pause(leg, 3)
    leg.record("jobs_after", _jobs(leg))
    leg.record("db_after_cancel", _db(leg))
    leg.record("sessions_unchanged", _db(leg) == db_before)
    leg.record("model_calls", _model_calls(leg) - calls_before)
    leg.record("store_after_cancel", _store(leg))
    leg.shot("draft-cancelled")
