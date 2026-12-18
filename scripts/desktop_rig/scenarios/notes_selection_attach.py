"""Composer "Selection from Notes" against a synthetic native boundary.

The leg's Electron main reads ``HERMES_DESKTOP_NOTE_READER_FIXTURE`` (development builds
only) instead of the macOS window list and Accessibility read, so the whole flow runs on
Linux with invented note text. The scenario puts a Notes window "Lecture 3 — Tides" in
front (a similarly titled "Lecture 3 — Tides draft" behind it), opens the composer's +
menu, previews the selection, switches the foreground to another note BEFORE Attach,
attaches, and checks the chip carries only the previewed text. Then it removes the chip
and tries a locked note, which must attach nothing:

    HERMES_DESKTOP_NOTE_READER_FIXTURE=<run scratch>/note-fixture.json \\
    just desktop-rig shoot scripts/desktop_rig/scenarios/notes_selection_attach.py \\
        --expect "main.menu_row=False" --expect "head.menu_row=True" --expect "head.frozen=True"

``NOTES_VIDEO=<dir>`` also records each leg into ``<dir>/<leg>/``.
"""

import json
import os
import time
from pathlib import Path

PID = 4242
BODY = (
    "Week 3 reading list and lecture notes.\n"
    "Spring tides happen when the sun and moon line up, so their pulls add together.\n"
    "Neap tides follow a week later, when the two pull at right angles.\n"
    "Bring the tide-table worksheet on Thursday."
)
SELECTED = "Spring tides happen when the sun and moon line up, so their pulls add together."
OTHER_BODY = "Lecture 4 is about ocean currents. Nothing here was reviewed."


def _window(wid, title):
    return {"app": "Notes", "bounds": {"x": 40, "y": 40, "width": 900, "height": 700}, "id": wid, "pid": PID,
            "title": title}


def _write(front, *, locked=False):
    fixture = Path(os.environ["HERMES_DESKTOP_NOTE_READER_FIXTURE"])
    titles = {"tides": "Lecture 3 \u2014 Tides", "other": "Lecture 4 \u2014 Currents"}
    order = [11, 12, 13] if front == "tides" else [13, 11, 12]
    named = {11: titles["tides"], 12: "Lecture 3 \u2014 Tides draft", 13: titles["other"]}
    text = BODY if front == "tides" else OTHER_BODY
    start = BODY.index(SELECTED) if front == "tides" else 0
    read = {"app": "Notes", "title": titles[front], "pid": PID, "sameTitleWindows": 1, "locked": locked,
            "text": "" if locked else text, "selectionStart": start,
            "selectionLength": len(SELECTED) if front == "tides" else len(OTHER_BODY)}
    fixture.write_text(json.dumps({"windows": [_window(w, named[w]) for w in order], "reads": {str(PID): read}}), encoding="utf-8")


def _key(leg, key, code, vk):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk)
    time.sleep(0.3)


ATTACH = "button.portal-composer-attach:not([disabled])"


def _open_menu(leg):
    leg.click(selector=ATTACH, timeout=60)
    leg.wait_for("!!document.querySelector('[role=menu]')", 10, "the + menu")
    leg.hold(0.8)


def run(leg):
    leg.assert_redesign_shell()
    leg.goto("/")
    # Wait out the boot splash; a fresh home's welcome cards can land after the first dismissal.
    ready = f"[...document.querySelectorAll({json.dumps(ATTACH)})].some(e => e.getBoundingClientRect().width > 0)"
    deadline = time.monotonic() + 180
    while not leg.eval(ready) and time.monotonic() < deadline:
        time.sleep(2)
        try:
            leg.dismiss_first_run()
        except RuntimeError:  # a card that needs another beat; Escape and look again
            _key(leg, "Escape", "Escape", 27)
    if not leg.eval(ready):
        leg.record("stuck_text", leg.eval("document.body.innerText.slice(0, 400)"))
        leg.shot("stuck")
        raise TimeoutError(f"[{leg.name}] the composer + button never became usable")
    video = os.environ.get("NOTES_VIDEO")
    if video:
        leg.start_video(Path(video) / leg.name)
    _write("tides")
    leg.shot("start")
    leg.hold(1.0)
    _open_menu(leg)
    has_row = bool(leg.eval("[...document.querySelectorAll('[role=menuitem]')]"
                            ".some(e => e.innerText.trim() === 'Selection from Notes')"))
    leg.record("menu_row", has_row)
    leg.shot("menu")
    if not has_row:
        _key(leg, "Escape", "Escape", 27)
        leg.record("frozen", False)
        if video:
            leg.hold(1.0)
            leg.stop_video()
        return

    leg.click("Selection from Notes")
    leg.wait_for("!!document.querySelector('[data-slot=note-selection-dialog]')", 15, "the preview dialog")
    leg.hold(1.5)
    leg.record("preview_source", leg.dom_text("[data-slot=note-selection-source]"))
    leg.shot("preview")

    # The user switches to another note before deciding; only the previewed text may travel.
    _write("other")
    leg.hold(0.8)
    leg.click("Attach")
    label = "Notes \u2014 Lecture 3 \u2014 Tides"
    leg.wait_for(f"!!document.querySelector('[aria-label={json.dumps(label)}]')", 10, "the note chip")
    leg.hold(1.2)
    refs = leg.eval("""(async () => (await import('/src/store/composer.ts')).$composerAttachments.get()
        .filter(a => a.kind === 'note').map(a => a.refText))()""")
    frozen = len(refs) == 1 and SELECTED in refs[0] and "Lecture 4" not in refs[0] and "Lecture 3" in refs[0]
    leg.record("frozen", frozen)
    leg.record("chip", label)
    leg.shot("chip")

    leg.click(f"Remove {label}")
    leg.wait_for(f"!document.querySelector('[aria-label={json.dumps(label)}]')", 10, "the chip removed")
    leg.hold(1.0)
    leg.record("removed", True)

    _write("tides", locked=True)
    _open_menu(leg)
    leg.click("Selection from Notes")
    leg.wait_text("This note is locked or has no readable text.", 10)
    leg.hold(1.5)
    leg.record("locked_attached", bool(leg.eval("""(async () => (await import('/src/store/composer.ts'))
        .$composerAttachments.get().some(a => a.kind === 'note'))()""")))
    leg.shot("locked")
    if video:
        leg.hold(1.0)
        leg.stop_video()
