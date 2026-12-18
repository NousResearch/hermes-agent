"""Two chats side by side, each with its own cited report: every report's evidence reads its own chat.

Each leg seeds two synthetic chats into its own home (no model call): ``Alpha`` read
``https://example.org/density`` and the returned page holds the listed quote; ``Beta`` tried the same
page and got ``HTTP 500``. Both replies cite ``[1][2]`` back to back, show ``items[1]`` in inline code
and attach their own report file. The scenario opens Alpha, docks Beta beside it, then on Alpha's reply hovers the second citation (counting resource loads and
socket sends against an idle control), Tabs from the sentence start to the second adjacent citation
and opens it with Enter. (The sidebar row menu at this build has no "Open in split", so when the row
menu lacks it the scenario docks Beta on the right with the store call that menu item makes, and
records which path ran under ``split_opened_by``.) It opens each chat's report from that chat's own file card and records the
read labels of source [2] in the report's evidence, then switches back to Alpha's report. A second
CDP socket records the window continuously (about 8 fps) for the whole leg.

    just desktop-rig shoot scripts/desktop_rig/scenarios/report_two_chats.py --run <id> \\
        --expect "head.alpha_links=2" --expect "head.code_links=0" --expect "head.focused_after_tab=2" \\
        --expect "head.requests_during_hover=0" --expect "head.hover_only_ws_methods=[]" \\
        --expect "head.opened_url=True" --expect "head.alpha_reads=ok+quote" --expect "head.beta_reads=failed" \\
        --expect "head.alpha_reads_again=ok+quote"
"""

import base64
import json
import subprocess
import threading
import time
from pathlib import Path

from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

ALPHA, BETA = "Alpha ice notes", "Beta ice notes"
PAGE = "https://example.org/density"
QUOTE = "liquid water is densest near four degrees"


def _report(title: str) -> str:
    return "\n".join([
        f"# {title}", "", "## Density", "", "### Findings", "", "Ice is less dense than liquid water.[1]", "",
        "## Temperature", "", "### Findings", "", "Liquid water is densest near four degrees.[2]", "",
        "## Sources", "", "[1] https://example.com/ice — Why ice floats",
        f"[2] {PAGE} — Water density tables", f'    > "{QUOTE}"', ""])


def _reply(name: str, path: Path) -> str:
    return "\n".join([
        f"{name}: ice floats because it is less dense than water.[1][2] In code, `items[1]` is the second item.",
        "", f"MEDIA:{path}", "", "## Sources", "", "[1] https://example.com/ice — Why ice floats",
        f"[2] {PAGE} — Water density tables", f'    > "{QUOTE}"'])


def _run_state(leg) -> dict:
    state = json.loads((leg.out_dir.parent / "state.json").read_text(encoding="utf-8-sig"))
    return next(row for row in state["legs"] if row["name"] == leg.name)


def _seed(leg) -> dict:
    """Two stored chats in the leg's own home, written with the leg tree's own SessionDB."""
    row = _run_state(leg)
    home = leg.out_dir.parent / "legs" / leg.name / "home"
    docs = home / "reports"
    docs.mkdir(parents=True, exist_ok=True)
    plan = []
    for name, ok in ((ALPHA, True), (BETA, False)):
        stem = name.split()[0].lower()
        path = docs / f"{stem}-report.md"
        path.write_text(_report(f"{name.split()[0]} report"), encoding="utf-8")
        result = ({"url": PAGE, "content": f"Tables: {QUOTE}, then it expands.", "error": None} if ok
                  else {"url": PAGE, "content": "", "error": "HTTP 500"})
        plan.append({"title": name, "reply": _reply(name.split()[0], path), "result": json.dumps({"results": [result]}),
                     "call": f"call_{stem}"})
    code = f"""
import json, time, uuid
from hermes_state import SessionDB
db = SessionDB(); out = {{}}
for chat in json.loads({json.dumps(json.dumps(plan))}):
    sid = time.strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:6]
    db.create_session(sid, 'desktop'); db.set_session_title(sid, chat['title'])
    db.append_message(sid, 'user', 'How dense is ice compared with water?')
    db.append_message(sid, 'assistant', '', tool_calls=[{{'id': chat['call'], 'type': 'function',
        'function': {{'name': 'web_extract', 'arguments': json.dumps({{'urls': [{PAGE!r}]}})}}}}])
    db.append_message(sid, 'tool', chat['result'], tool_name='web_extract', tool_call_id=chat['call'])
    db.append_message(sid, 'assistant', chat['reply'])
    out[chat['title']] = sid
db.close(); print(json.dumps(out))
"""
    env = {"HOME": str(home), "HERMES_HOME": str(home / ".hermes"), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8",
           "TMPDIR": str(leg.out_dir)}
    proc = subprocess.run([row["python"], "-c", code], cwd=row["tree"], env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=180, check=False)
    if proc.returncode:
        raise RuntimeError(f"[{leg.name}] seed failed: {proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


class _Recorder:
    """Continuous capture on its own CDP socket: frames land at wall-clock pace, not per step."""

    def __init__(self, leg, fps: float = 8.0):
        host, port = leg._ws.remote_address[:2]
        self._ws = connect(f"ws://{host}:{port}{leg._ws.request.path}", max_size=128 * 1024 * 1024)
        self._dir = leg.out_dir / f"{leg.name}-video"
        self._dir.mkdir(exist_ok=True)
        self._gap = 1.0 / fps
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        n = 0
        while not self._stop.is_set():
            started = time.time()
            n += 1
            try:
                self._ws.send(json.dumps({"id": n, "method": "Page.captureScreenshot",
                                          "params": {"format": "jpeg", "quality": 85}}))
                while True:
                    msg = json.loads(self._ws.recv(timeout=10))
                    if msg.get("id") == n:
                        break
                data = msg.get("result", {}).get("data")
                if data:
                    (self._dir / f"{time.time():.3f}.jpg").write_bytes(base64.b64decode(data))
            except (TimeoutError, WebSocketException, ValueError):  # a reload or a slow frame: keep recording
                time.sleep(0.2)
            time.sleep(max(0.0, self._gap - (time.time() - started)))

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=40)
        self._ws.close()


RESOURCES = "performance.getEntriesByType('resource').length"
WS_COUNT = """(() => {
  if (!window.__rigWs) {
    window.__rigWs = { sends: 0, methods: [] }
    const send = WebSocket.prototype.send
    WebSocket.prototype.send = function (...args) {
      window.__rigWs.sends += 1
      const m = typeof args[0] === 'string' && args[0].match(/"method":"([^"]+)"/)
      window.__rigWs.methods.push(m ? m[1] : 'other')
      return send.apply(this, args)
    }
  }
  return window.__rigWs.sends
})()"""
# The message element holding a chat's reply (matched by its leading name).
def message(lead: str) -> str:
    return f"""[...document.querySelectorAll('[data-message-id]')].find(m =>
    [...m.querySelectorAll('p')].some(p => p.innerText.startsWith({lead!r})) && m.getBoundingClientRect().width > 0)"""
# A chat's own file card button, found inside that chat's reply.
def open_preview(owner: str) -> str:
    return f"""[...({owner})?.querySelectorAll('button') ?? []].find(b => b.innerText.trim() === 'Open preview')"""
VISIBLE_READER = """[...document.querySelectorAll('[data-slot="report-reader"]')].find(e => e.checkVisibility())"""
# Read labels of source [2] in the visible report's evidence after jumping to the second Findings.
READS = """(() => { const r = VISIBLE; const e = r?.querySelector('[data-slot="report-evidence"] [data-citation-id="2"] [data-slot="report-retrievals"]'); if (!e) return null;
  return [...e.querySelectorAll('[data-retrieval-status]')].map(c => c.dataset.retrievalStatus
    + (c.dataset.quoteFound ? '+quote' : '')).join(',') || e.dataset.state || '' })()""".replace("VISIBLE", VISIBLE_READER)


def _center(leg, finder: str):
    return leg.eval(f"""(() => {{ const e = {finder}; if (!e) return null; e.scrollIntoView({{block: 'nearest'}});
        const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()""")


def _mouse(leg, point, kind: str = "mouseMoved", button: str = "none") -> None:
    leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button=button, clickCount=1)


def _click(leg, finder: str, button: str = "left") -> None:
    point = _center(leg, finder)
    if point is None:
        raise RuntimeError(f"[{leg.name}] nothing to click for {finder}")
    _mouse(leg, point)
    time.sleep(0.4)
    for kind in ("mousePressed", "mouseReleased"):
        _mouse(leg, point, kind, button)
    time.sleep(0.9)


def _key(leg, name: str, code: int) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=name, code=name, windowsVirtualKeyCode=code)


def _sidebar_row(title: str) -> str:
    return f"""[...document.querySelectorAll('a, button, [role=button]')].filter(e => e.getBoundingClientRect().width > 0
        && e.textContent.trim().replace(/^•\\s*/, '').startsWith({title!r}))
        .sort((a, b) => a.getBoundingClientRect().x - b.getBoundingClientRect().x)[0]"""


def _menu_item(label: str) -> str:
    return f"""[...document.querySelectorAll('[role=menuitem]')].find(e => e.textContent.trim().startsWith({label!r}))"""


def _open_split(leg, title: str) -> str:
    """Sidebar row → right click → "Open in split" (its trigger docks the chat on the right)."""
    _click(leg, _sidebar_row(title), "right")
    time.sleep(0.6)
    leg.record("split_menu_items", leg.eval("[...document.querySelectorAll('[role=menuitem]')].map(e => e.textContent.trim())"))
    if leg.eval(f"!!({_menu_item('Open in split')})"):
        _click(leg, _menu_item("Open in split"))
        return "context-menu"
    _key(leg, "Escape", 27)
    return "menu-missing"


def run(leg):
    ids = _seed(leg)
    leg.record("chats", ids)
    leg.eval("setTimeout(() => location.reload(), 50)")
    time.sleep(6)
    leg.assert_redesign_shell(timeout=120)
    leg.dismiss_first_run()
    recorder = _Recorder(leg)
    try:
        _run(leg, ids)
    except (RuntimeError, TimeoutError) as exc:  # keep this leg's records and the other leg's run
        leg.record("error", f"{type(exc).__name__}: {exc}"[:400])
        leg.shot("error")
    finally:
        time.sleep(1.5)
        recorder.stop()


def _run(leg, ids):
    is_head = not leg.name.endswith("base")
    leg.eval("""(async () => { const s = await import('/src/store/preview.ts');
        for (const t of s.$previewTabs.get()) s.closeRightRailTab(t.id); return true })()""")
    leg.eval(WS_COUNT)
    leg.eval(f"location.hash = {json.dumps('#/' + ids[ALPHA] + '?profile=default')}")
    leg.wait_text("Alpha: ice floats", 60)
    time.sleep(1.5)
    opened = _open_split(leg, BETA)
    deadline = time.time() + 10
    while opened == "context-menu" and time.time() < deadline and not leg.eval(f"!!({message('Beta:')})"):
        time.sleep(0.5)
    if not leg.eval(f"!!({message('Beta:')})"):
        leg.shot("split-attempt")
        # Labelled fallback: the store call the menu item makes.
        leg.eval(f"""(async () => {{ const s = await import('/src/store/session-states.ts');
            s.openSessionTile({ids[BETA]!r}, 'right'); return true }})()""")
        opened = f"{opened}+store-fallback"
    leg.record("split_opened_by", opened)
    leg.wait_for(f"!!({message('Beta:')})", 30, "Beta beside Alpha")
    time.sleep(1.5)
    leg.record("both_visible", bool(leg.eval(f"!!({message('Alpha:')}) && !!({message('Beta:')})")))
    leg.shot("two-chats")

    alpha = message("Alpha:")
    links = f"[...(({alpha})?.querySelectorAll('[data-slot=\"citation-link\"]') ?? [])]"
    leg.record("alpha_links", leg.eval(f"{links}.length"))
    leg.record("code_text", leg.eval(f"[...(({alpha})?.querySelectorAll('code') ?? [])].map(c => c.textContent)"))
    leg.record("code_links", leg.eval(f"[...(({alpha})?.querySelectorAll('code') ?? [])]"
                                      ".filter(c => c.closest('a') || c.querySelector('a')).length"))
    if is_head and leg.eval(f"{links}.length") >= 2:
        # Idle control first (the app's socket polls on its own), then hover the second adjacent citation.
        before = (leg.eval(RESOURCES), leg.eval(WS_COUNT))
        time.sleep(1.7)
        leg.record("ws_sends_idle_control", leg.eval(WS_COUNT) - before[1])
        before = (leg.eval(RESOURCES), leg.eval(WS_COUNT))
        _mouse(leg, _center(leg, f"{links}[1]"))
        time.sleep(1.2)
        leg.record("hover_card", leg.dom_text("[data-slot='citation-card']"))
        leg.record("requests_during_hover", leg.eval(RESOURCES) - before[0])
        leg.record("ws_sends_during_hover", leg.eval(WS_COUNT) - before[1])
        hover_window = (before[1], leg.eval(WS_COUNT))
        leg.record("ws_methods_during_hover", leg.eval(f"window.__rigWs.methods.slice({before[1]})"))
        leg.shot("hover-second-citation")
        _mouse(leg, [40, 40])
        time.sleep(0.6)

        # Caret at the start of Alpha's sentence, Tab to [1], Tab to [2], Enter opens [2].
        start = leg.eval(f"""(() => {{ const p = [...(({alpha}).querySelectorAll('p'))].find(e => e.innerText.startsWith('Alpha:'));
            const r = document.createRange(); r.setStart(p.firstChild, 0); r.setEnd(p.firstChild, 3);
            const b = r.getBoundingClientRect(); return [b.x + 2, b.y + b.height / 2] }})()""")
        for kind in ("mousePressed", "mouseReleased"):
            _mouse(leg, start, kind, "left")
        _mouse(leg, [40, 40])
        for _ in range(2):
            _key(leg, "Tab", 9)
            time.sleep(0.9)
        leg.record("focused_after_tab", leg.eval("document.activeElement?.dataset?.citationId ?? null"))
        leg.shot("keyboard-second-citation")
        _key(leg, "Enter", 13)
        time.sleep(2.5)
        leg.record("opened_url", bool(leg.eval(f"""(async () => {{ const s = await import('/src/store/preview.ts');
            return JSON.stringify(s.$previewTabs.get()).includes({PAGE!r}) }})()""")))
        leg.shot("keyboard-opened")
        leg.eval(f"""(async () => {{ const s = await import('/src/store/preview.ts');
            for (const t of s.$previewTabs.get()) if (JSON.stringify(t).includes({PAGE!r})) s.closeRightRailTab(t.id);
            return true }})()""")
        time.sleep(1)

    for name, key in (("Alpha:", "alpha_reads"), ("Beta:", "beta_reads")):
        _click(leg, open_preview(message(name)))
        leg.wait_text(f"{name[:-1]} report", 30)
        time.sleep(1.5)
        leg.record(f"{key}_reader", bool(leg.eval(f"!!({VISIBLE_READER})")))
        leg.record(f"{key}_tab_session", leg.eval("""(async () => { const s = await import('/src/store/preview.ts');
            const t = s.$previewTabs.get().at(-1); return t?.sessionId ?? null })()"""))
        if not leg.eval(f"!!({VISIBLE_READER})"):
            leg.shot(f"{name[:-1].lower()}-report")
            continue
        toggle = f"({VISIBLE_READER}).querySelector('[data-slot=\"report-outline-toggle\"]')"
        if leg.eval(f"{toggle}?.getAttribute('aria-expanded') === 'false'"):
            _click(leg, toggle)
        _click(leg, f"""[...({VISIBLE_READER}).querySelectorAll('[data-slot="report-outline"] button')]
            .filter(b => b.innerText.trim() === 'Findings')[1]""")
        time.sleep(1)
        leg.record(key, leg.eval(READS))
        leg.shot(f"{name[:-1].lower()}-report-evidence")

    if is_head:
        # Back to Alpha: reopen its report from Alpha's own card (Beta's preview replaced it in the rail).
        _click(leg, open_preview(message("Alpha:")))
        leg.wait_text("Alpha report", 30)
        time.sleep(1.5)
        toggle = f"({VISIBLE_READER}).querySelector('[data-slot=\"report-outline-toggle\"]')"
        if leg.eval(f"{toggle}?.getAttribute('aria-expanded') === 'false'"):
            _click(leg, toggle)
        _click(leg, f"""[...({VISIBLE_READER}).querySelectorAll('[data-slot="report-outline"] button')]
            .filter(b => b.innerText.trim() === 'Findings')[1]""")
        time.sleep(1)
        leg.record("alpha_title_again", leg.eval(f"({VISIBLE_READER})?.querySelector('h1')?.innerText ?? null"))
        leg.record("alpha_reads_again", leg.eval(READS))
        leg.shot("alpha-report-again")
        # A hover may only overlap the app's own periodic polls: every method sent while hovering must
        # also be sent while nothing is hovered (before the hover, or in the rest of the leg).
        methods = leg.eval("window.__rigWs.methods")
        idle = set(methods[:hover_window[0]] + methods[hover_window[1]:])
        leg.record("hover_only_ws_methods", sorted(set(methods[hover_window[0]:hover_window[1]]) - idle))
