"""A background tab misses more updates than its gateway can replay, and its history reload fails.

Chat EVICT is opened as a tab (sidebar row > Open in new tab) while chat MAIN stays the main
selection. EVICT's reply is a long stream (1500 chunks). Once it starts, the renderer's gateway
socket is closed and every redial is pointed at a closed port until the stream is over, so the
gateway's bounded replay ring for EVICT overflows past the tab's cursor: the reconnect replay
cannot cover the gap and asks for a snapshot (``session.replay_gap``). The tab's authoritative
``session.resume`` for EVICT is then rejected on the wire (method renamed, so the gateway answers
a real JSON-RPC error) for the first ``FAILS`` reads. Records the replay gap, the rejected reads,
whether the tab says its history may be incomplete, resubmitted prompts, then reloads through the
tab's own button and checks the full reply (``w1499``) is back.

    just desktop-rig shoot scripts/desktop_rig/scenarios/tile_history_eviction.py \\
        --expect "head.notice_after_failure=shown" --expect "head.history_recovered=yes"
"""

import base64
import json
import time

FAILS = 3  # the first read plus both automatic retries

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

FOCUS = """(async () => { const f = await import('/src/store/session-focus.ts');
  return f.$focusedStoredSessionId.get() })()"""

NOTICE = """(() => { const n = document.querySelector('[data-slot="tile-history-gap"]');
  return n && n.getBoundingClientRect().width > 0 ? 'shown' : 'none' })()"""


def tile_text(chat: str) -> str:
    return f"""(async () => {{ const t = await import('/src/store/session-states.ts');
      const tile = t.$sessionTiles.get().find(x => x.storedSessionId === {json.dumps(chat)});
      const s = tile && tile.runtimeId ? t.$sessionStates.get()[tile.runtimeId] : null;
      return s ? JSON.stringify(s.messages.filter(m => m.role === 'assistant').map(m => m.parts)) : '' }})()"""


def shim(chat: str) -> str:
    return f"""(() => {{
      const s = (window.__ev = window.__ev || {{}});
      s.fails = {FAILS}; s.rejected = 0; s.sent = []; s.resumes = []; s.hold = false; s.gaps = []; s.chat = {json.dumps(chat)};
      if (s.installed) return true;
      s.installed = true;
      const Native = window.WebSocket;
      window.WebSocket = new Proxy(Native, {{ construct(target, args) {{
        const url = String(args[0] || '');
        const sock = new target(s.hold && url.includes('/api/ws') ? 'ws://127.0.0.1:9/api/ws' : url, ...args.slice(1));
        if (url.includes('/api/ws') && !s.hold) s.socket = sock;
        return sock;
      }} }});
      const send = Native.prototype.send;
      Native.prototype.send = function (data) {{
        if (String(this.url).includes('/api/ws')) s.socket = this;
        try {{
          const f = JSON.parse(data);
          if (f && f.method) s.sent.push(f.method);
          if (f && f.method === 'session.resume' && f.params && f.params.session_id === s.chat) {{
            s.resumes.push(f.params);
            if (f.params.omit_messages === false && s.fails > 0 && s.armed) {{
              s.fails -= 1; s.rejected += 1; f.method = 'session.resume.snapshot_unavailable'; data = JSON.stringify(f);
            }}
          }}
        }} catch {{}}
        return send.call(this, data);
      }};
      return true }})()"""


GAP_WATCH = """(async () => { const g = await import('/src/store/gateway.ts'); const gw = g.activeGateway();
  if (!gw || window.__ev.watching) return !!gw; window.__ev.watching = true;
  gw.onEvent(e => { if (e.type === 'session.replay_gap') window.__ev.gaps.push(e.session_id) }); return true })()"""


def send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def new_chat(leg, text: str, answered: bool) -> str:
    known = {sid for sid, _ in leg.eval(SESSIONS)}
    leg.goto("/")
    time.sleep(1.5)
    send(leg, text)
    leg.wait_for(f"{SESSIONS}.then(r => r.some(([id]) => !{json.dumps(sorted(known))}.includes(id)))", 60, f"{text!r} listed")
    chat = next(sid for sid, _ in leg.eval(SESSIONS) if sid not in known)
    if answered:
        leg.wait_for(f"{SESSIONS}.then(r => r.some(([id, n]) => id === {json.dumps(chat)} && n >= 2))", 60, f"{chat} answered")
    return chat


def row_point(tag: str) -> str:
    return f"""(() => {{ const e = [...document.querySelectorAll('[data-slot="row-button"]')]
      .find(e => e.getBoundingClientRect().width > 0 && e.innerText.includes({json.dumps(tag)}));
      if (!e) return null; e.scrollIntoView({{block: 'center'}}); const r = e.getBoundingClientRect();
      return [r.x + r.width / 2, r.y + r.height / 2] }})()"""


class Video:
    def __init__(self, leg):
        self.leg, self.dir, self.n = leg, leg.out_dir / f"{leg.name}-evict-video", 0
        self.dir.mkdir(parents=True, exist_ok=True)

    def frame(self) -> None:
        data = self.leg.cdp("Page.captureScreenshot", format="jpeg", quality=80)["data"]
        (self.dir / f"{self.n:05d}.jpg").write_bytes(base64.b64decode(data))
        self.n += 1

    def hold(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.frame()
            time.sleep(0.5)


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    tag = f"r{int(time.time())}"
    main = new_chat(leg, f"main {tag}", answered=True)
    evict = new_chat(leg, f"evict {tag} [delay:8] [stream:1500:10]", answered=False)
    leg.eval(shim(evict))
    leg.eval(f"location.hash = {json.dumps('#/' + main)}")
    time.sleep(2)

    leg.wait_for(f"!!{row_point('evict ' + tag)}", 30, "evict row")
    point = leg.eval(row_point(f"evict {tag}"))
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="right", clickCount=1)
    time.sleep(0.6)
    leg.click("Open in new tab")
    leg.wait_for(f"{FOCUS}.then(f => f === {json.dumps(evict)})", 30, "evict tab focused")
    leg.eval("(async () => { const g = await import('/src/store/gateway.ts'); "
             "await g.activeGateway()?.request('commands.catalog', {}).catch(() => null); return true })()")
    leg.wait_for("!!window.__ev.socket", 30, "gateway socket captured")
    leg.wait_for(GAP_WATCH, 30, "replay-gap watch")
    video = Video(leg)

    # The stream has started on screen: drop the socket and keep every redial away until it ends.
    leg.wait_for(f"{tile_text(evict)}.then(t => t.includes('w10 '))", 60, "evict stream started")
    submits_before = leg.eval("window.__ev.sent.filter(m => m === 'prompt.submit').length")
    leg.eval("(() => { window.__ev.hold = true; window.__ev.armed = true; window.__ev.socket.close(); return true })()")
    video.hold(20)
    leg.eval("(() => { window.__ev.hold = false; return true })()")
    leg.wait_for("window.__ev.rejected >= 1", 60, "the tab's snapshot read rejected")
    leg.wait_for(GAP_WATCH, 30, "replay-gap watch on the new socket")
    # Room for the automatic snapshot retries (2 s, then 10 s) to run and fail.
    video.hold(16)

    leg.record("replay_gaps_for_tab", leg.eval("window.__ev.gaps.length"))
    leg.record("snapshot_reads_rejected", leg.eval("window.__ev.rejected"))
    leg.record("notice_after_failure", leg.eval(NOTICE))
    leg.record("tab_text_has_end_before_reload", "yes" if "w1499" in (leg.eval(tile_text(evict)) or "") else "no")
    leg.shot("evicted-tab-after-failed-snapshot")

    if leg.eval(NOTICE) == "shown":
        leg.click("Reload history")
        for _ in range(20):
            video.frame()
            if leg.eval(NOTICE) == "none" and "w1499" in (leg.eval(tile_text(evict)) or ""):
                break
            time.sleep(0.5)
    video.hold(2)

    resumes = leg.eval("window.__ev.resumes")
    leg.record("notice_after_reload", leg.eval(NOTICE))
    leg.record("history_recovered", "yes" if "w1499" in (leg.eval(tile_text(evict)) or "") else "no")
    leg.record("prompts_resubmitted", leg.eval("window.__ev.sent.filter(m => m === 'prompt.submit').length") - submits_before)
    leg.record("authoritative_reads", sum(1 for r in resumes if r.get("omit_messages") is False))
    leg.record("read_owner_keys", sorted({k for r in resumes for k in r if k in ("profile", "connection_id", "target_profile")}))
    leg.record("video_frames", video.n)
    leg.shot("evicted-tab-after-reload")
