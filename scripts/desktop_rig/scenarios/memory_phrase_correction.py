"""Correct one phrase of a saved memory from "Where this came from…" in the Memory Graph.

The scenario seeds the leg's MEMORY.md itself (the backend reads it on every request): a compound
note whose old office city also appears in a sibling detail, plus an unrelated memory. On a leg
whose dialog shows the saved text it double-clicks the office city with a real pointer, picks
Correct selection, types the new city, checks the occurrence picker and preview, saves, and reads
MEMORY.md back: only that occurrence may change. It then starts a second correction, rewrites the
entry on disk the way another writer would, saves, and requires a refusal with the other writer's
text left untouched:

    just desktop-rig shoot scripts/desktop_rig/scenarios/memory_phrase_correction.py \\
        --expect "head.has_correction=True" --expect "main.has_correction=False" \\
        --expect "head.only_city_changed=True" --expect "head.stale_refused=True" \\
        --expect "head.actions_visible=True" --expect "head.layout_ok=True"

``PHRASE_CORRECTION_VIDEO=<dir>`` also records the page into ``<dir>/<leg>/``.
"""

import importlib.util
import json
import os
import time
from pathlib import Path

def _load_memory_sources():
    """The Memory Graph helpers of the sibling scenario (scenarios load by path, not as a package)."""
    spec = importlib.util.spec_from_file_location("desktop_rig_memory_sources", Path(__file__).with_name("memory_sources.py"))
    if spec is None or spec.loader is None:
        raise ImportError("memory_sources.py scenario not found")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ms = _load_memory_sources()

DELIM = "\n§\n"
NOTE = "Office is in Porto. Badge pickup at the Porto front desk. Parking spot 14."
CORRECTED = "Office is in Lisbon. Badge pickup at the Porto front desk. Parking spot 14."
OTHER_WRITER = "Office is in Lisbon. Badge pickup at the Porto front desk. Parking spot 22."
SIBLING = "User prefers tea over coffee"
DIALOG = ms.DIALOG
TEXT = f"{DIALOG} [data-memory-text]"

# Centre of the n-th occurrence of `word` inside the saved text, measured on the rendered glyphs.
WORD_POINT = """(() => {
  const el = document.querySelector(%s); const node = el && el.firstChild;
  if (!node) return null;
  let at = -1; for (let i = 0; i <= %d; i++) { at = node.data.indexOf(%s, at + 1); if (at < 0) return null; }
  const r = document.createRange(); r.setStart(node, at); r.setEnd(node, at + %d);
  const b = r.getBoundingClientRect(); const x = b.left + b.width / 2, y = b.top + b.height / 2;
  const hit = document.elementFromPoint(x, y);
  return {x, y, ok: b.width > 0 && !!hit && (hit === el || el.contains(hit)), at};
})()"""


def memory_file(leg) -> Path:
    return leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "memories" / "MEMORY.md"


def write_memories(leg, *entries) -> None:
    path = memory_file(leg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(DELIM.join(entries), encoding="utf-8")


def read_memories(leg) -> list:
    return [e.strip() for e in memory_file(leg).read_text(encoding="utf-8-sig").split(DELIM) if e.strip()]


def double_click_word(leg, checks, word: str, nth: int = 0) -> None:
    """Select a word the way a user does: a real double-click on its glyphs."""
    point = leg.wait_for(WORD_POINT % (json.dumps(TEXT), nth, json.dumps(word), len(word)), 10, f"word {word!r}")
    checks.actions.append({"what": f"double-click {word!r} #{nth + 1}", "ok": point["ok"], "inView": point["ok"],
                           "inDialog": True, "onTarget": point["ok"], "hit": "memory text"})
    if not point["ok"]:
        raise RuntimeError(f"[{leg.name}] {word!r} is not under the pointer: {point}")
    x, y = point["x"], point["y"]
    leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y, button="none")
    leg.hold(0.3)
    for count in (1, 2):
        for kind in ("mousePressed", "mouseReleased"):
            leg.cdp("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", buttons=1, clickCount=count)
    leg.hold(0.6)


def type_replacement(leg, text: str) -> None:
    leg.wait_for("document.activeElement && document.activeElement.getAttribute('aria-label') === 'Corrected phrase'",
                 10, "replacement field focused")
    ms.key(leg, "a", "KeyA", 65, modifiers=2)
    leg.cdp("Input.insertText", text=text)
    leg.hold(0.8)


def run(leg):
    write_memories(leg, NOTE, SIBLING)
    ms.escape(leg)
    leg.goto("/")
    leg.dismiss_first_run()
    video = os.environ.get("PHRASE_CORRECTION_VIDEO")
    checks = ms.Checks(leg)
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg, checks)
        leg.hold(1.5)
    finally:
        checks.finish()
        if video:
            concat = leg.stop_video()
            frames = sum(1 for line in concat.read_text(encoding="utf-8-sig").splitlines() if line.startswith("file "))
            leg.record("video_frames", frames)
            if frames == 0:
                raise RuntimeError(f"[{leg.name}] the recording has no frames")


def _drive(leg, checks):
    leg.hold(1.0)
    ms.NODES["office"] = "Office is in Porto"
    ms.open_memory_graph(leg, checks)
    ms.open_source(leg, checks, "office", "Office is in Porto")
    has = bool(leg.eval(f"!!document.querySelector({json.dumps(TEXT)})"))
    leg.record("has_correction", has)
    if not has:  # the base build: the dialog lists sources only
        leg.shot("before-dialog")
        ms.escape(leg)
        return

    double_click_word(leg, checks, "Porto", 0)
    leg.record("selected", leg.eval("getSelection().toString()"))
    checks.must_press(ms.by_text(f"{DIALOG} button", "Correct selection"), "dialog: Correct selection")
    type_replacement(leg, "Lisbon")
    leg.record("occurrences", leg.eval(f"[...document.querySelectorAll('{DIALOG} input[type=radio]')].map(r => r.checked)"))
    preview = leg.dom_text(f"{DIALOG} [role=group]") or ""
    leg.record("preview_shows_correction", CORRECTED in preview)
    checks.layout("preview")
    leg.shot("preview")

    checks.must_press(ms.by_text(f"{DIALOG} button", "Save correction"), "dialog: Save correction")
    leg.wait_for(f"document.querySelector({json.dumps(DIALOG)}).innerText.includes('Only the selected phrase changed')",
                 20, "correction saved")
    leg.wait_for(f"document.querySelector({json.dumps(DIALOG)}).innerText.includes('Edited by you in the memory graph')",
                 20, "source re-read after the correction")
    leg.hold(1.0)
    after = read_memories(leg)
    leg.record("memories_after", after)
    leg.record("only_city_changed", after == [CORRECTED, SIBLING])
    checks.layout("saved")
    leg.shot("saved")

    # A second correction while another writer changes the same memory underneath it.
    double_click_word(leg, checks, "14", 0)
    checks.must_press(ms.by_text(f"{DIALOG} button", "Correct selection"), "dialog: Correct selection (2)")
    type_replacement(leg, "15")
    write_memories(leg, OTHER_WRITER, SIBLING)
    checks.must_press(ms.by_text(f"{DIALOG} button", "Save correction"), "dialog: Save correction (stale)")
    alert = leg.wait_for(f"(document.querySelector('{DIALOG} [role=alert]') || {{}}).innerText", 20, "refusal")
    time.sleep(0.5)
    leg.record("stale_alert", alert)
    leg.record("stale_refused", alert.startswith("Not saved:") and read_memories(leg) == [OTHER_WRITER, SIBLING])
    checks.layout("stale")
    leg.shot("stale")
    ms.escape(leg)
