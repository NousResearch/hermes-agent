"""Where a memory came from (LIFE-030): right-click a memory in the Memory Graph.

Seed each leg home first (after ``up``, before ``shoot``) with three memories: one saved in a
chat that read two files (one later made unreadable), one saved in a chat that was then deleted,
and one hand-written entry with no record. The scenario opens the Memory Graph from the command
palette, right-clicks each memory node with a real right button, and on a leg whose menu has
"Where this came from…" opens the dialog, shoots it, and finally uses its Open chat button and
checks the chat that opens is the one in ``MEMORY.md.sources.json``:

    just desktop-rig shoot scripts/desktop_rig/scenarios/memory_sources.py \\
        --expect "head.menu_has_source=True" --expect "main.menu_has_source=False"

``MEMORY_SOURCES_VIDEO=<dir>`` also records the page into ``<dir>/<leg>/`` (see
``Leg.stop_video``).
"""

import json
import os
import time
from pathlib import Path

MENU_ITEM = "Where this came from…"
NODES = {"office": "Office is in Lisbon", "tea": "User prefers tea over coffee", "legacy": "Legacy note: standup"}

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

DIALOG = "[role=dialog]"


def key(leg, name: str, code: str, vk: int, modifiers: int = 0) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=name, code=code, windowsVirtualKeyCode=vk, modifiers=modifiers)


def open_memory_graph(leg) -> None:
    """The user's path: the command palette (Ctrl+K), type, pick Memory Graph."""
    key(leg, "k", "KeyK", 75, modifiers=2)
    leg.wait_for("!!document.querySelector('[cmdk-input]')", 15, "command palette")
    leg.hold(0.4)
    leg.cdp("Input.insertText", text="memory graph")
    leg.hold(0.8)
    leg.wait_for("[...document.querySelectorAll('[cmdk-item]')].some(e => e.innerText.trim() === 'Memory Graph')",
                 15, "Memory Graph in the palette")
    _click_item(leg, "Memory Graph")
    leg.wait_for("location.hash.startsWith('#/starmap')", 20, "memory graph route")
    leg.wait_for(NODE_POINT % json.dumps(NODES["office"]), 30, "memory nodes on the canvas")
    leg.hold(4.0)  # the layout settles; positions are re-read right before each click


def _click_item(leg, text: str) -> None:
    point = leg.eval(f"""(() => {{ const e = [...document.querySelectorAll('[cmdk-item]')]
        .find(e => e.innerText.trim() === {json.dumps(text)}); const r = e.getBoundingClientRect();
        return [r.x + r.width / 2, r.y + r.height / 2] }})()""")
    leg._press(point)


def right_click_node(leg, label: str) -> list:
    point = leg.wait_for(NODE_POINT % json.dumps(label), 15, f"node {label!r}")
    leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=point[0], y=point[1], button="none")
    leg.hold(0.6)
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="right", buttons=2, clickCount=1)
    leg.wait_for("!!document.querySelector('[role=menu]')", 10, f"node menu for {label!r}")
    leg.hold(0.8)
    return point


def menu_items(leg) -> list:
    return leg.eval("[...document.querySelectorAll('[role=menu] [role=menuitem]')].map(e => e.innerText.trim())")


def click_menu_item(leg, text: str) -> None:
    leg.click(text, timeout=10)


def escape(leg) -> None:
    key(leg, "Escape", "Escape", 27)
    leg.hold(0.6)


def show_source(leg, tag: str, label: str) -> str:
    right_click_node(leg, label)
    click_menu_item(leg, MENU_ITEM)
    leg.wait_for(f"!!document.querySelector('{DIALOG}') && document.querySelector('{DIALOG}').innerText.includes('Where this memory came from')",
                 20, f"source dialog for {tag}")
    leg.hold(1.5)
    text = leg.dom_text(DIALOG)
    leg.record(f"dialog_{tag}", text)
    leg.shot(f"dialog-{tag}")
    return text


def run(leg):
    run_dir = leg.out_dir.parent
    sidecar = run_dir / "legs" / leg.name / "home" / ".hermes" / "memories" / "MEMORY.md.sources.json"
    entries = json.loads(sidecar.read_text())["entries"] if sidecar.exists() else {}
    office_chat = next((r.get("session_id") for r in entries.values() if r.get("files")), None)
    leg.record("seeded_office_chat", office_chat)
    escape(leg)
    leg.goto("/")
    leg.dismiss_first_run()
    video = os.environ.get("MEMORY_SOURCES_VIDEO")
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg, office_chat)
    finally:
        if video:
            leg.record("video_frames", str(leg.stop_video()))


def _drive(leg, office_chat):
    leg.hold(1.0)
    open_memory_graph(leg)
    leg.shot("graph")
    right_click_node(leg, NODES["office"])
    items = menu_items(leg)
    leg.record("menu_items", items)
    leg.record("menu_has_source", MENU_ITEM in items)
    leg.shot("menu")
    if MENU_ITEM not in items:  # the base build: nothing more to show
        escape(leg)
        return
    click_menu_item(leg, MENU_ITEM)
    leg.wait_for(f"!!document.querySelector('{DIALOG}')", 20, "source dialog")
    leg.hold(1.5)
    office = leg.dom_text(DIALOG)
    leg.record("dialog_office", office)
    leg.record("office_chat_available", "Office move planning" in office and "Open chat" in office)
    leg.record("office_lease_no_access", "Unavailable: no permission to read the file" in office)
    leg.shot("dialog-office")
    escape(leg)

    tea = show_source(leg, "tea", NODES["tea"])
    leg.record("tea_chat_deleted", "Unavailable: the chat was deleted" in tea)
    escape(leg)
    legacy = show_source(leg, "legacy", NODES["legacy"])
    leg.record("legacy_unattributed", "No source was recorded for this memory" in legacy)
    escape(leg)

    # The outcome: Open chat on the available source opens that very chat.
    right_click_node(leg, NODES["office"])
    click_menu_item(leg, MENU_ITEM)
    leg.wait_for(f"!!document.querySelector('{DIALOG}')", 20, "source dialog (again)")
    leg.hold(1.2)
    leg.eval(f"""(() => {{ const b = [...document.querySelectorAll('{DIALOG} button')].find(b => b.innerText.trim() === 'Open chat' && !b.disabled);
        b.setAttribute('data-rig', 'open-chat'); return true }})()""")
    leg.click(selector='[data-rig="open-chat"]', timeout=10)
    leg.wait_for(f"location.hash.includes({json.dumps(office_chat or '')})", 20, "the source chat's route")
    leg.wait_text("Read my lease and remember where the office is.", 30)
    leg.hold(2.5)
    leg.record("opened_chat_route", leg.eval("location.hash.split('?')[0]"))
    leg.record("opened_source_chat", bool(office_chat) and office_chat in leg.eval("location.hash"))
    leg.shot("opened-chat")
    time.sleep(0.1)
