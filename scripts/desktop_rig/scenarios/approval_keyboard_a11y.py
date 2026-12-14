"""A command approval card answered with the keyboard only, read the way a screen reader reads it.

The fake model answers ``rig:run <command>`` with one ``terminal`` tool call, so the real gateway
raises a real approval card. With no pointer at all the scenario Tabs from the composer to the card,
reads the card's and its buttons' accessible names from Chromium's accessibility tree, presses the
reject button with Enter, then records every live-region text change on the page (what a screen
reader would announce) and where keyboard focus landed:

    just desktop-rig shoot scripts/desktop_rig/scenarios/approval_keyboard_a11y.py \\
        --expect "head.arrival_spoken_count=1" --expect "head.outcome_announcements=1" \\
        --expect "head.focus_after=composer"

Set ``RIG_FLOW_FRAMES=1`` to also save a timed frame sequence (``<run>/shots/<leg>-flow/``) for a
flow video.
"""

import json
import os
import time

CARD = "[data-slot=\"tool-approval-card\"]"
VISIBLE_CARD = f"[...document.querySelectorAll('{CARD}')].find(e => e.getBoundingClientRect().width > 0 && !e.closest('[aria-hidden=true]'))"

# Every text a live region gets while the scenario runs: what VoiceOver / Narrator / Orca would speak.
# Installed once per page: a later shoot on the same page (no reload) only clears the list, or every
# earlier observer would push its own copy of each announcement.
WATCH = """(() => {
  window.__rigSpoken = [];
  if (window.__rigWatching) return true;
  window.__rigWatching = true;
  const seen = new WeakMap();
  const live = n => n.nodeType === 1 && (n.matches('[aria-live]:not([aria-live=off]),[role=status],[role=alert],[role=log]'));
  const regionOf = n => { for (let e = n.nodeType === 1 ? n : n.parentElement; e; e = e.parentElement) if (live(e)) return e; return null };
  const note = region => {
    const text = (region.innerText || region.textContent || '').trim();
    if (text && seen.get(region) !== text) { seen.set(region, text); window.__rigSpoken.push(text) }
    else if (!text) seen.set(region, '');
  };
  new MutationObserver(ms => { for (const m of ms) { const r = regionOf(m.target); if (r) note(r);
    for (const a of m.addedNodes) if (a.nodeType === 1) { if (live(a)) note(a); a.querySelectorAll?.('[aria-live],[role=status],[role=alert]').forEach(note) } } })
    .observe(document.body, {subtree: true, childList: true, characterData: true});
  return true })()"""

FOCUS = """(() => { const a = document.activeElement; if (!a || a === document.body) return 'body';
  if (a.closest('[data-slot="composer-rich-input"],[contenteditable=true]')) return 'composer';
  const card = a.closest('[data-slot="tool-approval-card"]');
  if (card) return 'card:' + (a === card ? 'group' : (a.getAttribute('aria-label') || a.innerText || '').trim());
  return (a.tagName + ' ' + (a.getAttribute('aria-label') || a.innerText || '').trim()).slice(0, 80) })()"""


class Frames:
    """A timed frame sequence of the live window for a flow video (CDP screenshots, wall-clock stamped)."""

    def __init__(self, leg):
        self.leg = leg
        self.on = os.environ.get("RIG_FLOW_FRAMES") == "1"
        self.dir = leg.out_dir / f"{leg.name}-flow"
        self.index = []
        if self.on:
            self.dir.mkdir(parents=True, exist_ok=True)

    def grab(self, hold: float = 0.0) -> None:
        if not self.on:
            return
        import base64
        data = self.leg.cdp("Page.captureScreenshot", format="jpeg", quality=85)["data"]
        path = self.dir / f"{len(self.index):05d}.jpg"
        path.write_bytes(base64.b64decode(data))
        self.index.append({"file": path.name, "t": time.time()})
        if hold:
            time.sleep(hold)

    def wait(self, expr: str, timeout: float, what: str):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = self.leg.eval(expr)
            if value:
                return value
            self.grab()
            time.sleep(0.15)
        raise TimeoutError(f"[{self.leg.name}] timed out waiting for {what}")

    def save(self) -> None:
        if self.on:
            (self.dir / "index.json").write_text(json.dumps(self.index))


def _key(leg, key: str, code: str, vk: int, shift: bool = False) -> None:
    mods = 8 if shift else 0
    # Enter must carry its text: a focused button activates on the key's character, which rawKeyDown never sends.
    down = {"type": "keyDown", "text": "\r"} if key == "Enter" else {"type": "rawKeyDown"}
    for event in (down, {"type": "keyUp"}):
        leg.cdp("Input.dispatchKeyEvent", key=key, code=code, windowsVirtualKeyCode=vk, modifiers=mods, **event)
    time.sleep(0.25)


def _ax(leg, selector_js: str) -> list[dict]:
    """Chromium's accessibility view of the element *selector_js* finds and its named descendants."""
    obj = leg.cdp("Runtime.evaluate", expression=selector_js)["result"]
    if obj.get("subtype") == "null" or "objectId" not in obj:
        return []
    nodes = leg.cdp("Accessibility.getPartialAXTree", objectId=obj["objectId"], fetchRelatives=False)["nodes"]
    own = nodes[0] if nodes else {}
    out = [{"role": own.get("role", {}).get("value"), "name": own.get("name", {}).get("value"),
            "description": next((p["value"].get("value") for p in own.get("properties", []) if p["name"] == "describedby"), None)}]
    desc = leg.cdp("Accessibility.queryAXTree", objectId=obj["objectId"], role="button")["nodes"]
    out += [{"role": "button", "name": n.get("name", {}).get("value")} for n in desc if not n.get("ignored")]
    return out


def run(leg):
    leg.cdp("Accessibility.enable")
    _key(leg, "Escape", "Escape", 27)
    leg.goto("/")
    leg.dismiss_first_run()
    frames = Frames(leg)
    token = f"r{int(time.time())}"
    leg.wait_for("!!document.querySelector('[contenteditable=true]')", 60, "composer")
    leg.eval("document.querySelector('[contenteditable=true]').focus()")
    leg.eval(WATCH)
    frames.grab(0.5)
    leg.cdp("Input.insertText", text=f"rig:run rm -rf ./rig-{token}-build")
    frames.grab(0.6)
    _key(leg, "Enter", "Enter", 13)
    frames.wait(f"!!{VISIBLE_CARD}", 120, "the approval card")
    time.sleep(1.5)
    frames.grab()
    leg.record("focus_on_arrival", leg.eval(FOCUS))
    arrival = leg.eval("window.__rigSpoken.slice()")
    leg.record("arrival_announcements", arrival)
    # How many times the card's arrival was spoken (by any live region): exactly once is the goal.
    leg.record("arrival_spoken_count", sum(1 for s in arrival if "Needs your input" in s or "Approval needed" in s))

    # Keyboard only: the card sits just above the composer, so Shift+Tab walks back into it.
    path = []
    for _ in range(25):
        where = leg.eval(FOCUS)
        path.append(where)
        if where.startswith("card:"):
            break
        _key(leg, "Tab", "Tab", 9, shift=True)
        frames.grab()
    leg.record("tab_path", path)
    leg.record("card_ax", _ax(leg, VISIBLE_CARD))
    leg.shot("card-focused")

    # Keep walking back through the card's buttons until the reject answer has focus, then press it with Enter.
    reached = None
    for _ in range(10):
        where = leg.eval(FOCUS)
        if where.lower() in ("card:reject", "card:deny"):
            reached = where
            break
        _key(leg, "Tab", "Tab", 9, shift=True)
        frames.grab(0.3)
    leg.record("reject_reached", reached)
    if not reached:
        frames.save()
        return
    frames.grab(0.8)
    spoken_before = leg.eval("window.__rigSpoken.length")
    _key(leg, "Enter", "Enter", 13)
    try:
        frames.wait(f"!{VISIBLE_CARD}", 30, "the card to leave")
        leg.record("card_left", True)
    except TimeoutError:
        leg.record("card_left", False)
    for _ in range(12):
        frames.grab()
        time.sleep(0.25)
    spoken = leg.eval(f"window.__rigSpoken.slice({spoken_before})")
    leg.record("after_answer_announcements", spoken)
    leg.record("outcome_announcements", sum(1 for s in spoken if "rig-" in s))
    focus = leg.eval(FOCUS)
    leg.record("focus_after", focus)
    leg.record("focus_in_same_chat", leg.eval(
        "(() => { const a = document.activeElement; const c = a && a.closest('[data-composer-target]');"
        " return !!c && !!c.querySelector('[data-slot=\"tool-approval-stack\"]') })()"))
    leg.shot("after-reject")
    frames.save()
