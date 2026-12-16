"""Where a memory came from (LIFE-030): right-click a memory in the Memory Graph.

Seed each leg home first (after ``up``, before ``shoot``) with three memories: one saved in a
chat that read two long-named files (one later made unreadable) and was then continued by a
compression continuation, one saved in a chat that was then deleted, and one hand-written entry
with no record. The scenario opens the Memory Graph from the command palette, right-clicks each
memory node with a real right button and, on a leg whose menu has "Where this came from…",
opens the dialog for each memory. Its View chat button shows that exact chat read-only inside
the dialog: the route must not change, the transcript must hold the cited chat's own turns and
none of its continuation's. Every pointer action is checked visible first (in the viewport,
inside the dialog when there is one, and ``document.elementFromPoint`` at the click point lands
on the target), and every dialog state is checked for its bounds and horizontal overflow:

    just desktop-rig shoot scripts/desktop_rig/scenarios/memory_sources.py \\
        --expect "head.menu_has_source=True" --expect "main.menu_has_source=False" \\
        --expect "head.view_chat_exact=True" --expect "head.route_unchanged=True" \\
        --expect "head.layout_ok=True" --expect "head.actions_visible=True"

``MEMORY_SOURCES_VIDEO=<dir>`` also records the page into ``<dir>/<leg>/`` (see
``Leg.stop_video``); the take fails if no frame arrived.
"""

import json
import os
import time
from pathlib import Path

MENU_ITEM = "Where this came from…"
NODES = {"office": "Office is in Lisbon", "tea": "User prefers tea over coffee", "legacy": "Legacy note: standup"}
OFFICE_TURNS = ("Read my lease and remember where the office is.",
                "The lease names Lisbon. Saved to memory: Office is in Lisbon.")
CONTINUATION_MARK = "CONTINUATION-ONLY"
READ_ONLY_NOTE = "This exact chat, read-only. Later continuations are not shown."
DIALOG = "[role=dialog]"

# The StarMap component keeps node positions and the camera in refs; read them from its fiber
# so the right-click lands on the node the way a pointer would.
NODE_POINT = """(() => {
  const canvas = [...document.querySelectorAll('canvas')].find(c => c.getBoundingClientRect().width > 200);
  if (!canvas) return null;
  const key = Object.keys(canvas).find(k => k.startsWith('__reactFiber$'));
  let fiber = canvas[key], nodes = null, vp = null;
  for (; fiber && !(nodes && vp); fiber = fiber.return) {
    for (let h = fiber.memoizedState; h && typeof h === 'object' && 'memoizedState' in h; h = h.next) {
      const cur = h.memoizedState && h.memoizedState.current;
      if (!nodes && Array.isArray(cur) && cur.length && cur[0] && 'kind' in cur[0] && 'x' in cur[0]) nodes = cur;
      if (!vp && cur && typeof cur === 'object' && !Array.isArray(cur) && Object.keys(cur).sort().join() === 'k,x,y') vp = cur;
    }
  }
  if (!nodes || !vp) return null;
  const n = nodes.find(n => n.kind === 'memory' && String(n.label).startsWith(%s));
  if (!n) return null;
  const r = canvas.getBoundingClientRect();
  return [r.left + n.x * vp.k + vp.x, r.top + n.y * vp.k + vp.y];
})()"""

# Scroll the target into view, then prove a real pointer at its centre would hit it: inside the
# viewport, inside the open dialog (if any) and elementFromPoint is the target or a descendant.
PROBE = """((e) => {
  if (!e) return {ok: false, why: 'missing'};
  // No scrollIntoView: it scrolls an overflow-hidden dialog sideways and hides a clipped control.
  const r = e.getBoundingClientRect();
  const x = r.left + r.width / 2, y = r.top + r.height / 2;
  const d = e.closest('[role=dialog]');
  const dr = d && d.getBoundingClientRect();
  const hit = document.elementFromPoint(x, y);
  const inView = r.width > 0 && r.height > 0 && r.left >= 0 && r.top >= 0 && r.right <= innerWidth && r.bottom <= innerHeight;
  const inDialog = !dr || (r.left >= dr.left - 0.5 && r.right <= dr.right + 0.5 && r.top >= dr.top - 0.5 && r.bottom <= dr.bottom + 0.5);
  const onTarget = !!hit && (hit === e || e.contains(hit));
  return {ok: inView && inDialog && onTarget && !e.disabled, inView, inDialog, onTarget, disabled: !!e.disabled,
          hit: hit ? hit.tagName + ':' + (hit.innerText || '').trim().slice(0, 30) : null, point: [x, y]};
})(%s)"""

LAYOUT = """(() => {
  const d = document.querySelector('[role=dialog]');
  if (!d) return {ok: false, why: 'no dialog'};
  const r = d.getBoundingClientRect();
  const inView = r.left >= 0 && r.top >= 0 && r.right <= innerWidth && r.bottom <= innerHeight;
  const spill = [...d.querySelectorAll('*')].filter(e => {
    const b = e.getBoundingClientRect();
    return b.width > 0 && (b.right > r.right + 0.5 || b.left < r.left - 0.5);
  }).map(e => e.tagName + ':' + (e.innerText || '').trim().slice(0, 40));
  const docOverflow = document.documentElement.scrollWidth > document.documentElement.clientWidth;
  const hScroll = d.scrollWidth > d.clientWidth + 1;
  return {ok: inView && !spill.length && !docOverflow && !hScroll, inView, spill: spill.slice(0, 5), docOverflow, hScroll,
          rect: [r.left, r.top, r.width, r.height].map(Math.round), viewport: [innerWidth, innerHeight]};
})()"""


class Checks:
    """Every visibility and layout probe, kept so one failed probe fails the shoot's records."""

    def __init__(self, leg):
        self.leg, self.actions, self.layouts = leg, [], {}

    def press(self, finder: str, what: str, button: str = "left") -> bool:
        """Click like a user only when the target is drawn where it can be hit; False (recorded, no
        click) otherwise."""
        # Popovers and dialogs animate in: give the target up to 5 s to settle under the pointer.
        deadline = time.monotonic() + 5
        probe = self.leg.eval(PROBE % finder)
        while not probe.get("ok") and time.monotonic() < deadline:
            self.leg.hold(0.25)
            probe = self.leg.eval(PROBE % finder)
        self.actions.append({"what": what, **{k: probe.get(k) for k in ("ok", "inView", "inDialog", "onTarget", "hit")}})
        if not probe.get("ok"):
            self.actions[-1]["probe"] = probe
            return False
        x, y = probe["point"]
        self.leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y, button="none")
        self.leg.hold(0.3)
        buttons = 2 if button == "right" else 1
        for kind in ("mousePressed", "mouseReleased"):
            self.leg.cdp("Input.dispatchMouseEvent", type=kind, x=x, y=y, button=button, buttons=buttons, clickCount=1)
        self.leg.hold(0.4)
        return True

    def must_press(self, finder: str, what: str) -> None:
        if not self.press(finder, what):
            raise RuntimeError(f"[{self.leg.name}] {what!r} is not clickable where it is drawn: {self.actions[-1]}")

    def layout(self, tag: str) -> dict:
        result = self.leg.eval(LAYOUT)
        self.layouts[tag] = result
        self.leg.record(f"layout_{tag}", result)
        return result

    def finish(self) -> None:
        self.leg.record("actions", self.actions)
        self.leg.record("actions_visible", bool(self.actions) and all(a["ok"] for a in self.actions))
        # None on a leg that never opened the dialog (the base build).
        self.leg.record("layout_ok", all(v.get("ok") for v in self.layouts.values()) if self.layouts else None)


def key(leg, name: str, code: str, vk: int, modifiers: int = 0) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=name, code=code, windowsVirtualKeyCode=vk, modifiers=modifiers)


def escape(leg) -> None:
    key(leg, "Escape", "Escape", 27)
    leg.hold(0.6)


def by_text(scope: str, text: str) -> str:
    return (f"[...document.querySelectorAll({json.dumps(scope)})]"
            f".filter(e => e.getBoundingClientRect().width > 0 && e.innerText.trim() === {json.dumps(text)}).pop()")


def open_memory_graph(leg, checks: Checks) -> None:
    """The user's path: the command palette (Ctrl+K), type, pick Memory Graph."""
    key(leg, "k", "KeyK", 75, modifiers=2)
    leg.wait_for("!!document.querySelector('[cmdk-input]')", 15, "command palette")
    leg.hold(0.4)
    leg.cdp("Input.insertText", text="memory graph")
    leg.hold(0.8)
    leg.wait_for(f"!!({by_text('[cmdk-item]', 'Memory Graph')})", 15, "Memory Graph in the palette")
    # In the rig the palette's rows report pointer-events:none (elementFromPoint lands on the list),
    # so pick by keyboard: arrow until Memory Graph is highlighted and drawn in the viewport.
    for _ in range(6):
        if leg.eval("(document.querySelector('[cmdk-item][data-selected=true]') || {}).innerText?.trim() === 'Memory Graph'"):
            break
        key(leg, "ArrowDown", "ArrowDown", 40)
        leg.hold(0.2)
    sel = leg.wait_for("""(() => { const e = document.querySelector('[cmdk-item][data-selected=true]');
        if (!e || e.innerText.trim() !== 'Memory Graph') return null; const r = e.getBoundingClientRect();
        return {ok: r.width > 0 && r.top >= 0 && r.bottom <= innerHeight && r.left >= 0 && r.right <= innerWidth} })()""",
                       10, "Memory Graph highlighted")
    checks.actions.append({"what": "palette: Enter on Memory Graph", "ok": bool(sel.get("ok")), "inView": sel.get("ok"),
                           "inDialog": True, "onTarget": True, "hit": "keyboard"})
    key(leg, "Enter", "Enter", 13)
    leg.wait_for("location.hash.startsWith('#/starmap')", 20, "memory graph route")
    leg.wait_for(NODE_POINT % json.dumps(NODES["office"]), 30, "memory nodes on the canvas")
    leg.hold(4.0)  # the layout settles; positions are re-read right before each click


def right_click_node(leg, checks: Checks, label: str) -> None:
    point = leg.wait_for(NODE_POINT % json.dumps(label), 15, f"node {label!r}")
    # The node is drawn on the canvas: the target is the canvas at the node's own point.
    finder = (f"(() => {{ const h = document.elementFromPoint({point[0]}, {point[1]}); "
              f"return h && h.tagName === 'CANVAS' ? h : null }})()")
    probe = leg.eval(f"""(() => {{ const e = {finder}; const ok = !!e && {point[0]} >= 0 && {point[1]} >= 0
        && {point[0]} <= innerWidth && {point[1]} <= innerHeight; return {{ok, point: {json.dumps(point)}}} }})()""")
    checks.actions.append({"what": f"right-click node {label!r}", "ok": probe["ok"], "inView": probe["ok"],
                           "inDialog": True, "onTarget": probe["ok"], "hit": "CANVAS" if probe["ok"] else None})
    if not probe["ok"]:
        raise RuntimeError(f"[{leg.name}] node {label!r} is not under the pointer at {point}")
    leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=point[0], y=point[1], button="none")
    leg.hold(0.6)
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="right", buttons=2, clickCount=1)
    leg.wait_for("!!document.querySelector('[role=menu]')", 10, f"node menu for {label!r}")
    leg.hold(0.8)


def menu_items(leg) -> list:
    return leg.eval("[...document.querySelectorAll('[role=menu] [role=menuitem]')].map(e => e.innerText.trim())")


def open_source(leg, checks: Checks, tag: str, label: str) -> str:
    right_click_node(leg, checks, label)
    checks.must_press(by_text("[role=menu] [role=menuitem]", MENU_ITEM), f"menu: {MENU_ITEM} ({tag})")
    leg.wait_for(f"!!document.querySelector('{DIALOG}') && document.querySelector('{DIALOG}').innerText"
                 f".includes('Where this memory came from')", 20, f"source dialog for {tag}")
    leg.hold(1.5)
    text = leg.dom_text(DIALOG) or ""
    leg.record(f"dialog_{tag}", text)
    checks.layout(f"dialog_{tag}")
    leg.shot(f"dialog-{tag}")
    return text


def run(leg):
    run_dir = leg.out_dir.parent
    sidecar = run_dir / "legs" / leg.name / "home" / ".hermes" / "memories" / "MEMORY.md.sources.json"
    entries = json.loads(sidecar.read_text(encoding="utf-8-sig"))["entries"] if sidecar.exists() else {}
    office_chat = next((r.get("session_id") for r in entries.values() if r.get("files")), None)
    leg.record("seeded_office_chat", office_chat)
    escape(leg)
    leg.goto("/")
    leg.dismiss_first_run()
    video = os.environ.get("MEMORY_SOURCES_VIDEO")
    checks = Checks(leg)
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg, checks, office_chat)
        leg.hold(1.5)  # the last state stays on camera
    finally:
        checks.finish()
        if video:
            concat = leg.stop_video()
            frames = sum(1 for line in concat.read_text(encoding="utf-8-sig").splitlines() if line.startswith("file "))
            leg.record("video_frames", frames)
            if frames == 0:
                raise RuntimeError(f"[{leg.name}] the recording has no frames")


def _drive(leg, checks: Checks, office_chat):
    leg.hold(1.0)
    open_memory_graph(leg, checks)
    leg.shot("graph")
    right_click_node(leg, checks, NODES["office"])
    items = menu_items(leg)
    leg.record("menu_items", items)
    leg.record("menu_has_source", MENU_ITEM in items)
    leg.shot("menu")
    if MENU_ITEM not in items:  # the base build: nothing more to show
        escape(leg)
        return
    escape(leg)

    office = open_source(leg, checks, "office", NODES["office"])
    leg.record("office_lists_chat", "Office move planning" in office and "View chat" in office)
    leg.record("office_lease_no_access", "Unavailable: no permission to read the file" in office)
    leg.record("office_no_open_chat", "Open chat" not in office)
    # Long file names are shown by basename (truncated), never their directories.
    leg.record("office_no_directories", "acme-relocation-programme" not in office and "/home/" not in office)

    # View chat: the exact chat, read-only, in the dialog. The route must not move.
    route_before = leg.eval("location.hash")
    if not checks.press(by_text(f"{DIALOG} button", "View chat"), "dialog: View chat"):
        # Drawn outside the dialog (clipped) or covered: a user cannot click it, so neither do we.
        leg.record("view_chat_exact", None)
        leg.record("route_unchanged", None)
        escape(leg)
        _rest(leg, checks)
        return
    leg.wait_for(f"document.querySelector('{DIALOG}') && document.querySelector('{DIALOG}').innerText"
                 f".includes({json.dumps(READ_ONLY_NOTE)})", 20, "read-only transcript")
    leg.hold(1.5)
    route_after = leg.eval("location.hash")
    transcript = leg.dom_text(DIALOG) or ""
    turns = leg.eval(f"[...document.querySelectorAll('{DIALOG} ol li')].map(e => e.innerText.trim())")
    leg.record("transcript", transcript)
    leg.record("transcript_turns", turns)
    leg.record("route_before", route_before.split("?")[0])
    leg.record("route_after", route_after.split("?")[0])
    leg.record("route_unchanged", route_before == route_after)
    roles = [t.split("\n", 1)[0].strip().lower() for t in turns]
    exact = (roles == ["you", "hermes"] and turns[0].endswith(OFFICE_TURNS[0]) and turns[1].endswith(OFFICE_TURNS[1])
             and CONTINUATION_MARK not in transcript and "Office move planning" in transcript)
    leg.record("view_chat_exact", exact)
    leg.record("transcript_has_continuation", CONTINUATION_MARK in transcript)
    checks.layout("transcript")
    leg.shot("transcript")

    checks.must_press(by_text(f"{DIALOG} button", "Back"), "dialog: Back")
    leg.wait_for(f"document.querySelector('{DIALOG}') && document.querySelector('{DIALOG}').innerText.includes('View chat')",
                 10, "source list after Back")
    leg.hold(0.8)
    leg.record("back_returns_to_sources", "Office move planning" in (leg.dom_text(DIALOG) or ""))
    checks.layout("after_back")
    escape(leg)
    _rest(leg, checks)


def _rest(leg, checks: Checks):
    tea = open_source(leg, checks, "tea", NODES["tea"])
    leg.record("tea_chat_deleted", "Unavailable: the chat was deleted" in tea)
    leg.record("tea_view_chat_disabled", leg.eval(
        f"(() => {{ const b = {by_text(DIALOG + ' button', 'View chat')}; return !!b && b.disabled }})()"))
    escape(leg)
    legacy = open_source(leg, checks, "legacy", NODES["legacy"])
    leg.record("legacy_unattributed", "No source was recorded for this memory" in legacy)
    escape(leg)
    leg.record("final_route", leg.eval("location.hash").split("?")[0])
