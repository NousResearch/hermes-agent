"""Mute a memory from the Memory Graph, then check what a NEW chat's prompt carries.

Each leg seeds USER.md with a hobby and a preference, opens the Memory Graph, right-clicks the
hobby's node (found by the star map's own hit test) and shoots the menu. Where the menu offers
"Mute memory" it mutes it, shoots the toast and the graph (the node is drawn hollow), starts a new
chat and reads that chat's stored system prompt back from the leg's state.db; then it unmutes and
checks a second new chat gets the hobby again. Every leg also records whether USER.md still holds
the hobby. ``RIG_VIDEO=1`` also writes ``<leg>-flow.mp4`` (CDP frames at real timing).

    just desktop-rig shoot scripts/desktop_rig/scenarios/memory_mute.py \\
        --expect "head.has_mute=True" --expect "head.hobby_in_prompt_muted=False" \\
        --expect "head.other_in_prompt_muted=True" --expect "head.hobby_in_file_muted=True" \\
        --expect "head.hobby_in_prompt_unmuted=True" --expect "main.has_mute=False"
"""

import base64
import json
import os
import shutil
import sqlite3
import subprocess
import time

HOBBY = "Plays the cello on weekends"
OTHER = "Prefers metric units"
# textContent, not innerText: the menu's label row is CSS-uppercased ("PLAYS THE CELLO ...").
MENU_ITEMS = """[...document.querySelectorAll('[role="menuitem"]')].map(e => e.textContent.trim())"""
MENU_LABEL = "document.querySelector('[role=\"menu\"]')?.textContent ?? ''"
HITS = """(async () => {
  const { openStarMapNodeMenuFor } = await import('/src/app/starmap/context-menu-handle.ts')
  const c = document.querySelector('canvas'); const r = c.getBoundingClientRect(); const hits = []
  for (let y = r.top + 2; y < r.bottom; y += 3) for (let x = r.left + 2; x < r.right; x += 3)
    if (openStarMapNodeMenuFor(c, x, y) && !hits.some(h => Math.hypot(h[0] - x, h[1] - y) < 14)) hits.push([x, y])
  return hits
})()"""


class Frames:
    """Real-timing screen recording of one leg from CDP screenshots (the rig Electron is headless)."""

    def __init__(self, leg):
        self.leg, self.dir, self.stamps = leg, leg.out_dir / f"{leg.name}-frames", []
        self.on = os.environ.get("RIG_VIDEO") == "1"
        if self.on:
            shutil.rmtree(self.dir, ignore_errors=True)
            self.dir.mkdir(parents=True)

    def grab(self, seconds: float = 0.0) -> None:
        end = time.time() + seconds
        while self.on:
            data = self.leg.cdp("Page.captureScreenshot", format="jpeg", quality=88)["data"]
            path = self.dir / f"{len(self.stamps):05d}.jpg"
            path.write_bytes(base64.b64decode(data))
            self.stamps.append((time.time(), path))
            if time.time() >= end:
                return
            time.sleep(0.15)

    def write(self) -> None:
        if not self.on or len(self.stamps) < 2:
            return
        lines = []
        for (t0, path), (t1, _) in zip(self.stamps, self.stamps[1:] + [(self.stamps[-1][0] + 1.0, None)]):
            lines += [f"file '{path}'", f"duration {max(0.04, t1 - t0):.3f}"]
        listing = self.dir / "frames.txt"
        listing.write_text("\n".join(lines + [f"file '{self.stamps[-1][1]}'"]) + "\n", encoding="utf-8")
        out = self.leg.out_dir / f"{self.leg.name}-flow.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-vf", "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(out)], check=True, timeout=120)
        self.leg.record("video", str(out))


def _home(leg):
    return leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"


def _seed(leg) -> None:
    memories = _home(leg) / "memories"
    memories.mkdir(parents=True, exist_ok=True)
    (memories / "USER.md").write_text(f"{HOBBY}\n§\n{OTHER}", encoding="utf-8")
    (memories / "muted.json").unlink(missing_ok=True)


def _key(leg, name: str, code: str, vk: int) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=name, code=code, windowsVirtualKeyCode=vk)
    time.sleep(0.4)


def _open_graph(leg, rec: Frames) -> None:
    leg.goto("/starmap")
    leg.wait_for("!!document.querySelector('canvas')", 60, "the memory graph canvas")
    rec.grab(5)  # the force layout settles and the nodes fade in


def _clear_menus(leg) -> None:
    """Close an open menu, if any, and wait until the page takes pointer input again.

    Escape only when a menu is open: on the bare Memory Graph, Escape leaves the page for the
    chat view, and every later right-click then lands on the shell's app menu. Radix also keeps
    ``pointer-events: none`` on <body> for a moment after a modal menu closes.
    """
    if leg.eval("!!document.querySelector('[role=\"menu\"]')"):
        _key(leg, "Escape", "Escape", 27)
    leg.wait_for("!document.querySelector('[role=\"menu\"]') && getComputedStyle(document.body).pointerEvents !== 'none'",
                 10, "menus closed and pointer input restored")


def _open_hobby_menu(leg, rec: Frames) -> None:
    """Real right-click on the hobby's node: every hit the star map's own picker reports, until its menu names it."""
    hits = leg.wait_for(HITS, 30, "star-map nodes the picker can hit")
    leg.record("node_hits", len(hits))
    for x, y in hits:
        _clear_menus(leg)
        if leg.eval("location.hash") != "#/starmap":
            raise RuntimeError(f"[{leg.name}] left the Memory Graph while looking for the node")
        under = leg.eval(f"document.elementFromPoint({x}, {y})?.tagName ?? ''")
        if under != "CANVAS":
            continue
        leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        for kind in ("mousePressed", "mouseReleased"):
            leg.cdp("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="right", clickCount=1)
        time.sleep(0.6)
        if HOBBY in leg.eval(MENU_LABEL):
            rec.grab(1.5)
            return
    raise RuntimeError(f"[{leg.name}] no star-map node opened a menu naming {HOBBY!r} ({len(hits)} hits)")


def _stored_prompt(leg, session_id: str) -> str:
    with sqlite3.connect(f"file:{_home(leg) / 'state.db'}?mode=ro", uri=True, timeout=10) as conn:  # health: allow HX015 -- isolated rig database, read only after prompt persistence
        row = conn.execute("select s.system_prompt, p.prompt from sessions s left join system_prompts p"
                           " on p.hash = s.system_prompt_hash where s.id = ?", (session_id,)).fetchone()
    return (row and (row[0] or row[1])) or ""


def _new_chat_prompt(leg, rec: Frames, token: str) -> str:
    """Send one message in a NEW chat and return the system prompt that chat stored."""
    leg.goto("/")
    leg.wait_for("!!document.querySelector('[contenteditable=true]')", 30, "composer")
    leg.eval("document.querySelector('[contenteditable=true]').focus()")
    leg.cdp("Input.insertText", text=f"{token} plan my saturday")
    time.sleep(0.6)
    _key(leg, "Enter", "Enter", 13)
    sid = leg.wait_for("(() => { const id = location.hash.slice(2).split('?')[0]; return id && id.length > 8 ? id : null })()",
                       60, "the new chat's id")
    deadline = time.time() + 90
    while time.time() < deadline and not _stored_prompt(leg, sid):
        rec.grab(1)
    rec.grab(2)
    return _stored_prompt(leg, sid)


def _toggle(leg, rec: Frames, label: str, toast: str) -> None:
    leg.click(label)
    leg.wait_text(toast, 20)
    rec.grab(2)


def run(leg):
    rec = Frames(leg)
    run_token = f"r{int(time.time())}"
    _seed(leg)
    # The shell may have fetched (and cached) the graph before the seed landed: reload so the
    # Memory Graph reads the seeded home, and check the backend serves the hobby before shooting.
    leg.eval("location.reload()")
    time.sleep(3)
    leg.assert_redesign_shell()
    leg.dismiss_first_run()
    graph = leg.wait_for(
        "(async () => { const g = await window.hermesDesktop.api({ path: '/api/learning/graph' });"
        f" return JSON.stringify(g).includes({json.dumps(HOBBY)}) ? 'seen' : null }})()",
        60, "the backend's learning graph to list the seeded hobby")
    leg.record("graph_has_hobby", graph == "seen")
    _open_graph(leg, rec)
    leg.shot("graph-before")
    _open_hobby_menu(leg, rec)
    items = leg.eval(MENU_ITEMS)
    leg.record("menu_items", items)
    leg.record("has_mute", "Mute memory" in items)
    leg.shot("node-menu")

    if "Mute memory" not in items:  # main: nothing between keeping a memory and deleting it
        _clear_menus(leg)
        prompt = _new_chat_prompt(leg, rec, f"{run_token}a")
        leg.record("hobby_in_prompt_unmuted", HOBBY in prompt)
        rec.write()
        return

    _toggle(leg, rec, "Mute memory", "Memory muted")
    leg.shot("muted-toast")
    _clear_menus(leg)
    rec.grab(3)
    leg.record("ledger", json.loads((_home(leg) / "memories" / "muted.json").read_text(encoding="utf-8-sig")))
    leg.shot("graph-muted")
    prompt = _new_chat_prompt(leg, rec, f"{run_token}m")
    leg.record("hobby_in_prompt_muted", HOBBY in prompt)
    leg.record("other_in_prompt_muted", OTHER in prompt)
    leg.record("hobby_in_file_muted", HOBBY in (_home(leg) / "memories" / "USER.md").read_text(encoding="utf-8-sig"))
    leg.shot("new-chat-muted")

    _open_graph(leg, rec)
    _open_hobby_menu(leg, rec)
    _toggle(leg, rec, "Unmute memory", "Memory unmuted")
    leg.shot("unmuted-toast")
    leg.record("ledger_after_unmute", json.loads((_home(leg) / "memories" / "muted.json").read_text(encoding="utf-8-sig")))
    prompt = _new_chat_prompt(leg, rec, f"{run_token}u")
    leg.record("hobby_in_prompt_unmuted", HOBBY in prompt)
    rec.write()
