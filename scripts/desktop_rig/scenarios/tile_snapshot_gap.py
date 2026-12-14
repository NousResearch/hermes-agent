"""A background tab whose replay-gap snapshot fails.

Chat A is opened as a tab (sidebar row > Open in new tab) while chat B stays the main
selection. The gateway socket then receives the owner's real ``session.replay_gap`` frame for
A's runtime (the shape the owner sends when a viewer's subscription overflowed), and the
renderer's authoritative ``session.resume`` for A is turned into a rejected request on the
wire (its method renamed, so the gateway answers with a real JSON-RPC error) for the first
``FAILS`` attempts. Records whether A's tab says its history may be incomplete, that nothing
was resubmitted, then lets the snapshot through via the tab's own Reload history button.

    just desktop-rig shoot scripts/desktop_rig/scenarios/tile_snapshot_gap.py \\
        --expect "head.notice_after_failure=shown" --expect "head.notice_after_reload=none"
"""

import json
import time

FAILS = 3  # the first read plus both automatic retries

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

FOCUS = """(async () => { const f = await import('/src/store/session-focus.ts');
  const s = await import('/src/store/session.ts');
  return [s.$selectedStoredSessionId.get(), f.$focusedStoredSessionId.get()] })()"""

NOTICE = """(() => { const n = document.querySelector('[data-slot="tile-history-gap"]');
  return n && n.getBoundingClientRect().width > 0 ? 'shown' : 'none' })()"""

NOTICE_TEXT = """(() => document.querySelector('[data-slot="tile-history-gap"]')?.innerText ?? null)()"""


def tile_runtime(chat: str) -> str:
    return f"""(async () => {{ const t = await import('/src/store/session-states.ts');
      return t.$sessionTiles.get().find(x => x.storedSessionId === {json.dumps(chat)})?.runtimeId ?? null }})()"""


def wire_shim(chat: str) -> str:
    """Capture the gateway socket, count every outbound method, and reject the first FAILS
    authoritative (message-bearing) resumes for *chat* by renaming the method on the wire. The
    target lives on ``window`` so a re-shoot on the same page retargets the installed shim."""
    return f"""(() => {{
      window.__gapFails = {FAILS}; window.__gapSent = []; window.__gapRejected = 0; window.__gapResumes = [];
      window.__gapChat = {json.dumps(chat)};
      if (window.__gapShim) return true;
      window.__gapShim = true;
      const send = WebSocket.prototype.send;
      WebSocket.prototype.send = function (data) {{
        if (String(this.url).includes('/api/ws')) window.__gapSocket = this;
        try {{
          const frame = JSON.parse(data);
          if (frame && frame.method) window.__gapSent.push(frame.method);
          if (frame && frame.method === 'session.resume') window.__gapResumes.push(frame.params);
          if (frame && frame.method === 'session.resume' && frame.params &&
              frame.params.session_id === window.__gapChat && frame.params.omit_messages === false &&
              window.__gapFails > 0) {{
            window.__gapFails -= 1; window.__gapRejected += 1;
            frame.method = 'session.resume.snapshot_unavailable';
            data = JSON.stringify(frame);
          }}
        }} catch {{}}
        return send.call(this, data);
      }};
      return true }})()"""


def inject_gap(runtime_id: str) -> str:
    """Deliver the owner's replay-gap frame through the real socket's message path."""
    frame = {
        "jsonrpc": "2.0",
        "method": "event",
        "params": {"type": "session.replay_gap", "session_id": runtime_id,
                   "payload": {"replay_epoch": "rig-epoch", "latest_seq": 999}},
    }
    return f"""(() => {{ const ws = window.__gapSocket; if (!ws) return false;
      ws.dispatchEvent(new MessageEvent('message', {{ data: {json.dumps(json.dumps(frame))} }})); return true }})()"""


def send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def new_chat(leg, text: str) -> str:
    known = {sid for sid, _ in leg.eval(SESSIONS)}
    leg.goto("/")
    time.sleep(1.5)
    send(leg, text)
    leg.wait_for(
        f"{SESSIONS}.then(r => r.some(([id]) => !{json.dumps(sorted(known))}.includes(id)))", 60, f"chat {text!r} listed"
    )
    chat = next(sid for sid, _ in leg.eval(SESSIONS) if sid not in known)
    leg.wait_for(
        f"{SESSIONS}.then(r => r.some(([id, n]) => id === {json.dumps(chat)} && n >= 2))", 60, f"{chat} answered"
    )
    return chat


def row_point(tag: str) -> str:
    return f"""(() => {{ const e = [...document.querySelectorAll('[data-slot="row-button"]')]
      .find(e => e.getBoundingClientRect().width > 0 && e.innerText.includes({json.dumps(tag)}));
      if (!e) return null; e.scrollIntoView({{block: 'center'}}); const r = e.getBoundingClientRect();
      return [r.x + r.width / 2, r.y + r.height / 2] }})()"""


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    tag = f"r{int(time.time())}"
    chat_a = new_chat(leg, f"gap chat {tag}")
    new_chat(leg, f"main chat {tag}")
    time.sleep(2)

    leg.wait_for(f"!!{row_point('gap chat ' + tag)}", 30, "chat A row")
    point = leg.eval(row_point(f"gap chat {tag}"))
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="right", clickCount=1)
    time.sleep(0.6)
    leg.click("Open in new tab")
    leg.wait_for(f"{FOCUS}.then(([s, f]) => f === {json.dumps(chat_a)})", 30, "tab A focused")
    leg.wait_for(f"{tile_runtime(chat_a)}.then(Boolean)", 30, "tab A bound")
    runtime_a = leg.eval(tile_runtime(chat_a))
    leg.record("selected_focused", leg.eval(FOCUS))

    leg.eval(wire_shim(chat_a))
    # Any request makes the shim see the gateway socket.
    leg.eval("(async () => { const g = await import('/src/store/gateway.ts'); "
             "await g.activeGateway()?.request('commands.catalog', {}).catch(() => null); return true })()")
    leg.wait_for("!!window.__gapSocket", 30, "gateway socket captured")

    assert leg.eval(inject_gap(runtime_a)), "replay gap not delivered"
    leg.wait_for("window.__gapRejected >= 1", 30, "the snapshot read rejected")
    # Room for any automatic snapshot retries (2 s, then 10 s) to run and fail.
    time.sleep(16)

    sent = leg.eval("window.__gapSent")
    leg.record("snapshot_reads_rejected", leg.eval("window.__gapRejected"))
    leg.record("prompts_resent", sum(1 for method in sent if method == "prompt.submit"))
    leg.record("notice_after_failure", leg.eval(NOTICE))
    leg.record("notice_text", leg.eval(NOTICE_TEXT))
    leg.shot("tab-after-failed-snapshot")

    if leg.eval(NOTICE) == "shown":
        leg.click("Reload history")
        leg.wait_for(f"{NOTICE} === 'none'", 30, "notice cleared after the snapshot landed")
        time.sleep(1)

    leg.record("notice_after_reload", leg.eval(NOTICE))
    leg.record("resumes_sent", sum(1 for method in leg.eval("window.__gapSent") if method.startswith("session.resume")))
    leg.shot("tab-after-reload")
