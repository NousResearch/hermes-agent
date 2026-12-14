"""The floating HUD's Prompt snippets picker, driven in the HUD window the app really opens.

Opens the HUD through the app's own `openHud` and attaches to that second renderer over the same CDP
port. First on an empty composer: opens + -> Prompt snippets…, records the rows, closes the picker
with Escape (the composer stays empty), then picks "Draft first, then ask" when the leg has it (the
composer holds exactly the example), swaps its named file for another like a person would, and waits to
show nothing was sent. Then with a typed draft: Escape leaves the draft unchanged, and picking the
example keeps the draft with the example appended on a new line:

    just desktop-rig shoot scripts/desktop_rig/scenarios/hud_prompt_snippets.py \\
        --expect "head.has_draft_first=True" --expect "head.blank_insert_exact=True" \\
        --expect "head.blank_edited_not_sent=True" --expect "head.draft_kept_on_cancel=True" \\
        --expect "head.draft_kept_on_insert=True"

The HUD is chrome-free by design, so its shots are raw captures of that window (the rig's own
`shot` refuses anything outside the full redesign shell); the main window's shot is a normal one.
"""

import base64
import json
import time
import urllib.request

from scripts.desktop_rig.cdp import Leg

DRAFT = "Notes for Friday's planning call"
LABEL = "Draft first, then ask"
EXAMPLE = ("Read meeting-notes.md and draft a three-bullet summary of its action items here as a preview "
           "only. Do not edit, send or delete anything. Ask me before making any change.")
PLACEHOLDER = "meeting-notes.md"  # the named source a person swaps for their own
FILLED = "standup-2026-12-14.md"
EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE_EDITOR = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
PLUS = ("[...document.querySelectorAll('button[aria-haspopup=\"menu\"]')]"
        ".find(b => b.querySelector('.codicon-add') && b.getBoundingClientRect().width > 0)")


def _hud_ws(leg) -> str:
    state = json.loads((leg.out_dir.parent / "state.json").read_text(encoding="utf-8-sig"))
    port = next(row["cdp_port"] for row in state["legs"] if row["name"] == leg.name)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        for target in json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=2)):
            if target.get("type") == "page" and "win=hud" in target.get("url", ""):
                return target["webSocketDebuggerUrl"]
        time.sleep(0.5)
    raise RuntimeError(f"[{leg.name}] the HUD window never appeared on CDP :{port}")


def _capture(leg, hud, name: str) -> None:
    time.sleep(0.6)
    path = leg.out_dir / f"{leg.name}-{name}.png"
    path.write_bytes(base64.b64decode(hud.cdp("Page.captureScreenshot", format="png")["data"]))
    leg.shots[name] = str(path)


def _draft(hud) -> str:
    return hud.eval(f"{VISIBLE_EDITOR}.innerText.replace(/\\u00a0/g, ' ').trim()")


def _open_snippets(hud) -> list[str]:
    hud.eval(f"{PLUS}.setAttribute('data-rig', 'plus')")
    hud.click(selector='[data-rig="plus"]')  # Radix opens on a real pointerdown
    hud.click("Prompt snippets…")
    hud.wait_text("Pick a starter prompt", 15)
    return hud.eval("[...document.querySelectorAll('[role=dialog] li button')]"
                    ".map(b => b.querySelector('span span').innerText.trim())")


def _escape(hud) -> None:
    for kind in ("keyDown", "keyUp"):
        hud.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
    time.sleep(0.6)


def _clear(hud) -> None:
    hud.eval(f"{VISIBLE_EDITOR}.focus()")
    hud.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    time.sleep(0.6)


def _select_placeholder(hud) -> bool:
    return hud.eval(f"""(() => {{ const ed = {VISIBLE_EDITOR}; const w = document.createTreeWalker(ed, NodeFilter.SHOW_TEXT);
      let n; while ((n = w.nextNode())) {{ const i = n.data.indexOf({json.dumps(PLACEHOLDER)});
        if (i >= 0) {{ const r = document.createRange(); r.setStart(n, i); r.setEnd(n, i + {len(PLACEHOLDER)});
          const s = getSelection(); s.removeAllRanges(); s.addRange(r); return true }} }} return false }})()""")


def _blank_chat(leg, hud) -> None:
    """An empty composer: the example arrives on its own, stays editable, and is never sent."""
    _clear(hud)
    leg.record("blank_before", _draft(hud))
    rows = _open_snippets(hud)
    leg.record("rows", rows)
    leg.record("has_draft_first", LABEL in rows)
    _capture(leg, hud, "hud-snippets")
    _escape(hud)
    leg.record("blank_kept_on_cancel", _draft(hud) == "")
    if LABEL not in rows:
        return
    _open_snippets(hud)
    hud.click(selector="[role=dialog] li:last-child button")
    time.sleep(0.8)
    inserted = _draft(hud)
    leg.record("blank_after_insert", inserted)
    leg.record("blank_insert_exact", inserted == EXAMPLE)
    _capture(leg, hud, "hud-blank-inserted")
    leg.record("placeholder_selected", _select_placeholder(hud))
    hud.cdp("Input.insertText", text=FILLED)
    time.sleep(3.0)  # long enough for a send to have cleared the composer
    edited = _draft(hud)
    leg.record("blank_after_edit", edited)
    leg.record("blank_edited_not_sent", edited == EXAMPLE.replace(PLACEHOLDER, FILLED))
    leg.record("editable", hud.eval(f"{VISIBLE_EDITOR}.isContentEditable"))
    _capture(leg, hud, "hud-blank-edited")


def run(leg):
    leg.goto("/")
    time.sleep(1.0)
    leg.dismiss_first_run()
    leg.eval("(async () => { const h = await import('/src/store/hud.ts'); h.openHud(null); return true })()")
    hud = Leg(f"{leg.name}-hud", _hud_ws(leg), leg.out_dir, (960, 640))
    try:
        hud.wait_for(f"!!{VISIBLE_EDITOR}", 90, "the HUD composer")
        time.sleep(1.5)
        _blank_chat(leg, hud)

        _clear(hud)
        hud.cdp("Input.insertText", text=DRAFT)
        time.sleep(0.8)
        rows = _open_snippets(hud)
        _escape(hud)
        leg.record("draft_kept_on_cancel", _draft(hud) == DRAFT)

        if LABEL in rows:
            _open_snippets(hud)
            hud.click(selector="[role=dialog] li:last-child button")
            time.sleep(0.8)
            after = _draft(hud)
            leg.record("draft_after_insert", after)
            leg.record("draft_kept_on_insert", after.startswith(DRAFT) and "preview only" in after)
            _capture(leg, hud, "hud-inserted")
        _clear(hud)
    finally:
        hud.close()
        leg.eval("(async () => { const h = await import('/src/store/hud.ts'); h.closeHud(); return true })()")
