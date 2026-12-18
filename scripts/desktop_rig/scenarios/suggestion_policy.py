"""The empty chat's suggestion card follows each agent's own ``cron.proactive``, even when the
previous agent's "on" list arrives after the switch.

Each leg's home gets two agents with the same five pending offers: ``default`` (``cron.proactive``
unset, so on) and ``quiet`` (``cron.proactive: off``). The scenario shows the default landing, then
holds the default store's lock (a pending record carrying an unfinished claim makes the list read
wait for it), asks the card to read default's list again, switches to ``quiet`` through the
status-bar agent switcher, and only then releases the lock, so default's "on" answer lands while
``quiet`` is on screen. It records the cards after the switch and after the late answer, then types
and sends a chat message in ``quiet`` to show chat is untouched. ``SUGGESTION_POLICY_VIDEO=<dir>``
records the whole take (``<dir>/<leg>/frames.ffconcat``):

    just desktop-rig shoot scripts/desktop_rig/scenarios/suggestion_policy.py \\
        --expect "head.default_cards=3" --expect "head.quiet_cards=0" --expect "head.late_cards=0"
"""

import json
import os
import time
from pathlib import Path

ROWS = "[...document.querySelectorAll('[data-slot=\"suggestion-offers\"] li')]"
COMPOSER = "document.querySelector('[contenteditable=true]')"
FOCUSED = "document.querySelector('[data-slot=\"profile-switcher\"] button')?.innerText ?? null"
MESSAGE = "Hello from the quiet agent"

OFFERS = [
    {"id": "pack-lisbon", "kind": "step", "title": "Plan what to pack", "source": "catalog",
     "description": "", "draft": "Make me a packing list for Lisbon.", "dedup_key": "catalog:packing-list"},
    {"id": "daily", "kind": "job", "title": "Daily briefing", "source": "catalog", "description": "",
     "dedup_key": "catalog:daily-briefing",
     "job_spec": {"prompt": "Morning briefing.", "schedule": "0 8 * * *", "name": "Daily briefing"}},
    {"id": "weekly", "kind": "job", "title": "Weekly review", "source": "catalog", "description": "",
     "dedup_key": "catalog:weekly-review",
     "job_spec": {"prompt": "Weekly review.", "schedule": "0 18 * * 0", "name": "Weekly review"}},
    {"id": "workday", "kind": "job", "title": "Workday start reminder", "source": "catalog", "description": "",
     "dedup_key": "catalog:standup-reminder",
     "job_spec": {"prompt": "Start of day.", "schedule": "0 9 * * 1-5", "name": "Workday start reminder"}},
]
# Holds the list read on the store lock while the scenario owns it; released (no job) once it settles.
HELD = {"id": "held", "kind": "step", "title": "Held offer", "source": "catalog", "description": "",
        "draft": "x", "dedup_key": "catalog:held", "accepting_claim": "rig-hold", "accepting_at": "2026-12-15T09:00:00"}


def _home(leg) -> Path:
    return leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"


def _seed(home: Path, extra=()) -> None:
    cron = home / "cron"
    cron.mkdir(parents=True, exist_ok=True)
    rows = [{**o, "status": "pending", "created_at": "2026-12-15T09:00:00"} for o in [*OFFERS, *extra]]
    (cron / "suggestions.json").write_text(json.dumps({"suggestions": rows, "updated_at": "2026-12-15T09:00:00"}), encoding="utf-8")


def _seed_quiet(leg) -> None:
    quiet = _home(leg) / "profiles" / "quiet"
    quiet.mkdir(parents=True, exist_ok=True)
    base = (_home(leg) / "config.yaml").read_text(encoding="utf-8-sig")
    (quiet / "config.yaml").write_text(base.rstrip("\n") + "\ncron:\n  proactive: off\n", encoding="utf-8")
    _seed(quiet)


def _reload(leg) -> None:
    leg.eval("window.__policyReload = 1")
    leg.cdp("Page.reload")
    for _ in range(60):
        try:
            if not leg.eval("window.__policyReload === 1"):
                break
        except RuntimeError:
            pass
        time.sleep(0.5)


def _pause(leg, seconds: float) -> None:
    (leg.hold if getattr(leg, "_frames", None) is not None else time.sleep)(seconds)


def _switch_to(leg, name: str) -> None:
    """Open the status-bar agent switcher and pick ``name`` with real mouse clicks."""
    leg.click(selector="[data-slot='profile-switcher'] button")
    leg.wait_for(f"[...document.querySelectorAll('[role=menuitem]')].some(i => i.innerText.trim().startsWith({json.dumps(name)}))", 10, "the agent menu")
    point = leg.eval(f"""(() => {{
      const item = [...document.querySelectorAll('[role=menuitem]')].find(i => i.innerText.trim().startsWith({json.dumps(name)}));
      const r = item.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()""")
    leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=point[0], y=point[1])
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=1)


def run(leg):
    video = os.environ.get("SUGGESTION_POLICY_VIDEO")
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg)
    finally:
        if video:
            leg.record("video_frames", str(leg.stop_video()))


def _drive(leg):
    import fcntl  # the rig runs on Linux; a store lock held from outside the backend delays its list read

    _seed(_home(leg))
    _seed_quiet(leg)
    _reload(leg)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell(timeout=120)
    time.sleep(6)
    leg.record("default_cards", leg.eval(f"{ROWS}.length"))
    leg.record("default_agent", leg.eval(FOCUSED))
    leg.shot("default")

    # Delay default's next list behind its store lock, ask for it, then switch to quiet.
    _seed(_home(leg), extra=[HELD])
    lock_path = _home(leg) / "cron" / ".suggestions.json.lock"
    lock = open(lock_path, "a+", encoding="utf-8")
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        leg.eval("window.dispatchEvent(new Event('focus')), true")
        _pause(leg, 1)
        _switch_to(leg, "quiet")
        leg.wait_for(f"({FOCUSED} ?? '').includes('quiet')", 30, "the quiet agent")
        _pause(leg, 6)
        leg.record("quiet_agent", leg.eval(FOCUSED))
        leg.record("quiet_cards", leg.eval(f"{ROWS}.length"))
        leg.shot("quiet-before-late-answer")
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    _pause(leg, 6)  # default's delayed "on" list returns now, after the switch
    leg.record("late_cards", leg.eval(f"{ROWS}.length"))
    leg.record("late_agent", leg.eval(FOCUSED))
    leg.shot("quiet-after-late-answer")

    # Chat is untouched: type and send in quiet; the loopback model answers.
    leg.eval(f"(() => {{ {COMPOSER}.focus(); return true }})()")
    leg.cdp("Input.insertText", text=MESSAGE)
    leg.wait_for(f"({COMPOSER}?.innerText ?? '').includes('quiet agent')", 10, "the typed message")
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)
    leg.wait_for(f"document.body.innerText.includes({json.dumps(MESSAGE)}) && ({COMPOSER}?.innerText ?? '').trim() === ''", 30, "the sent message")
    _pause(leg, 6)
    leg.record("chat_sent", leg.eval(f"document.body.innerText.includes({json.dumps(MESSAGE)})"))
    leg.shot("quiet-chat")
