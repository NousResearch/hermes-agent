"""A tab's late history reload must not land in another machine's chat that has the same id.

Two fake machines, ``alpha`` and ``beta``, are saved in the window. On alpha, chat MAIN is answered
and chat EVICT streams a long reply (1500 chunks) in a tab (sidebar row > Open in new tab). The
gateway socket is dropped and every redial refused until the stream is over, so alpha's replay ring
overflows past the tab's cursor and the tab asks alpha for an authoritative snapshot. That snapshot
answer is HELD in the renderer (the request reaches alpha and succeeds; only its delivery waits).

Meanwhile beta gains a chat with the very same id, TWIN, holding a different short conversation.
The user closes the EVICT tab (the app refuses to open a same-id chat while it is open), switches
the window to beta and opens TWIN in the main view. Then alpha's held snapshot is delivered.
Records whether TWIN still shows its own words or alpha's stream (``w1499``), whether TWIN is
flagged as incomplete, that MAIN on alpha is untouched and that nothing was resubmitted.

    just desktop-rig up --leg base=<merge-base> --leg head=HEAD --machine alpha=HEAD --machine beta=HEAD
    just desktop-rig shoot --run <run> scripts/desktop_rig/scenarios/tile_history_twin_switch.py \\
        --expect "head.twin_contaminated=no" --expect "head.twin_flagged=none"
"""

import importlib.util
import json
import os
import subprocess
import time
from pathlib import Path

_spec = importlib.util.spec_from_file_location("rig_recorder", Path(__file__).with_name("rig_recorder.py"))
assert _spec and _spec.loader
_rec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rec)

TREE = Path(__file__).resolve().parents[3]

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

FOCUS = """(async () => { const f = await import('/src/store/session-focus.ts');
  return f.$focusedStoredSessionId.get() })()"""

NOTICE = """(() => { const n = [...document.querySelectorAll('[data-slot="tile-history-gap"]')]
  .filter(n => n.getBoundingClientRect().width > 0); return n.length ? 'shown' : 'none' })()"""


def chat_text(chat: str) -> str:
    """Every assistant part the window holds for *chat* (any runtime bound to that stored id)."""
    return f"""(async () => {{ const t = await import('/src/store/session-states.ts');
      return JSON.stringify(Object.values(t.$sessionStates.get()).filter(s => s.storedSessionId === {json.dumps(chat)})
        .map(s => s.messages.filter(m => m.role === 'assistant').map(m => m.parts))) }})()"""


SHIM = """(chat) => {
  const s = (window.__tw = window.__tw || {});
  s.chat = chat; s.sent = []; s.resumes = []; s.redialBlocked = false; s.holdReads = true; s.heldIds = []; s.queued = [];
  s.delivered = 0; s.gaps = []; s.allResumes = []; s.sockets = []; s.events = []; s.answers = [];
  if (s.installed) return true;
  s.installed = true;
  const Native = window.WebSocket;
  window.WebSocket = new Proxy(Native, { construct(target, args) {
    const url = String(args[0] || '');
    const sock = new target(s.redialBlocked && url.includes('/api/ws') ? 'ws://127.0.0.1:9/api/ws' : url, ...args.slice(1));
    if (url.includes('/api/ws') && !s.redialBlocked) s.socket = sock;
    if (url.includes('/api/ws')) {
      s.sockets.push({ at: Date.now(), blocked: s.redialBlocked, url: url.replace(/token=[^&]+/, 'token=*') });
      sock.addEventListener('close', () => s.sockets.push({ at: Date.now(), closed: true }));
    }
    return sock;
  } });
  const send = Native.prototype.send;
  Native.prototype.send = function (data) {
    if (String(this.url).includes('/api/ws')) s.socket = this;
    try {
      const f = JSON.parse(data);
      if (f && f.method) s.sent.push(f.method);
      if (f && f.method && f.method.startsWith('session.')) s.allResumes.push({ at: Date.now(), id: f.id, method: f.method,
        sid: f.params && f.params.session_id, omit: f.params && f.params.omit_messages, keys: Object.keys(f.params || {}) });
      if (f && f.method === 'session.resume' && f.params && f.params.session_id === s.chat) {
        s.resumes.push({ at: Date.now(), url: String(this.url), params: f.params });
        if (f.params.omit_messages !== true && s.holdReads && s.armed) s.heldIds.push(f.id);
      }
    } catch {}
    return send.call(this, data);
  };
  // Hold delivery of the held reads' answers: the gateway answered on alpha's socket; the app reads a
  // placeholder instead until release() hands the stashed line back to that same socket's listeners.
  const desc = Object.getOwnPropertyDescriptor(MessageEvent.prototype, 'data');
  const cache = new WeakMap();
  Object.defineProperty(MessageEvent.prototype, 'data', { configurable: true, enumerable: desc.enumerable, get() {
    const raw = desc.get.call(this);
    const target = this.target;
    if (typeof raw !== 'string' || !String((target && target.url) || '').includes('/api/ws') || this.__twReleased) return raw;
    if (cache.has(this)) return cache.get(this);
    const kept = [];
    for (const line of raw.split('\\n')) {
      try { const j = JSON.parse(line); const p = j.params || j;
        if (p && typeof p.type === 'string' && p.type.startsWith('session.')) s.events.push({ at: Date.now(), type: p.type, sid: p.session_id });
        if (j && j.id !== undefined && s.heldIds.includes(j.id) && (j.result !== undefined || j.error !== undefined)) {
          s.answers.push({ at: Date.now(), id: j.id, error: j.error !== undefined, messages: j.result && Array.isArray(j.result.messages) ? j.result.messages.length : null });
          s.queued.push({ line, target }); continue;
        }
      } catch {}
      kept.push(line);
    }
    const out = kept.length ? kept.join('\\n') : '{"jsonrpc":"2.0","method":"event","params":{"type":"rig.held"}}';
    cache.set(this, out);
    return out;
  } });
  s.release = () => {
    const q = s.queued.splice(0); s.heldIds = []; s.holdReads = false;
    s.releasedOn = q.map(({ target }) => ({ readyState: target.readyState, url: String(target.url).replace(/token=[^&]+/, 'token=*') }));
    for (const { line, target } of q) { const ev = new MessageEvent('message', { data: line }); ev.__twReleased = true; target.dispatchEvent(ev); s.delivered += 1; }
    return q.length;
  };
  return true;
}"""

GAP_WATCH = """(async () => { const g = await import('/src/store/gateway.ts'); const gw = g.activeGateway();
  if (!gw) return false; if (gw.__twWatch) return true; gw.__twWatch = true;
  gw.onEvent(e => { if (e.type === 'session.replay_gap') window.__tw.gaps.push(e.session_id) }); return true })()"""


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


def mouse(leg, point, button: str = "left") -> None:
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button=button, clickCount=1)


def machine_home(leg, label: str) -> Path:
    root = leg.out_dir.parent / "legs" / leg.name / "machines"
    hits = sorted(p for p in root.glob(f"*-{label}") if p.is_dir())
    if not hits:
        raise RuntimeError(f"[{leg.name}] no machine home for {label!r} under {root}")
    return hits[0] / "home"


def seed_twin(leg, chat: str, title: str, answer: str) -> None:
    """Give machine beta a chat with *chat*'s id and its own short conversation."""
    home = machine_home(leg, "beta")
    code = f"""
from pathlib import Path
from hermes_state import SessionDB
db = SessionDB(Path({str(home / '.hermes' / 'state.db')!r}))
db.create_session({chat!r}, 'desktop')
db.set_session_title({chat!r}, {title!r})
db.append_message({chat!r}, 'user', {title!r})
db.append_message({chat!r}, 'assistant', {answer!r})
db.close()
print('ok')
"""
    env = {"HOME": str(home), "HERMES_HOME": str(home / ".hermes"), "PATH": os.environ.get("PATH", ""),
           "LANG": "C.UTF-8", "TMPDIR": str(leg.out_dir)}
    proc = subprocess.run([str(TREE / "scripts" / "run-in-hermes-env"), "python", "-c", code], cwd=TREE, env=env,
                          capture_output=True, text=True, timeout=180, check=False)
    if proc.returncode:
        raise RuntimeError(f"[{leg.name}] twin seed failed: {proc.stderr[-2000:]}")


def close_tab(leg, tag: str, chat: str) -> str:
    """Close the EVICT tab with its own close control; report how it closed."""
    how = leg.eval(f"""(() => {{
      const label = [...document.querySelectorAll('[role="tab"], [data-slot*="tab"]')]
        .filter(e => e.getBoundingClientRect().width > 0 && e.innerText.includes({json.dumps(tag)}));
      for (const tab of label) {{
        const btn = [...tab.querySelectorAll('button'), ...(tab.parentElement ? tab.parentElement.querySelectorAll('button') : [])]
          .find(b => /close/i.test(b.getAttribute('aria-label') || ''));
        if (btn) {{ btn.click(); return 'close-button' }}
      }}
      return null }})()""")
    if how:
        return how
    leg.eval(f"""(async () => {{ const m = await import('/src/app/chat/session-tile.tsx');
      m.requestCloseSessionTile({json.dumps(chat)}); return true }})()""")
    return "store-close"


DIAG = """(async () => { const t = await import('/src/store/session-states.ts'); const w = window.__tw || {};
  return { chat: w.chat, armed: w.armed, heldIds: w.heldIds, queued: (w.queued || []).length, delivered: w.delivered,
    sentTail: (w.sent || []).slice(-40), resumes: w.allResumes, gaps: w.gaps, events: (w.events || []).slice(-40),
    sockets: (w.sockets || []).slice(-12), answers: w.answers, releasedOn: w.releasedOn, socketUrl: w.socket ? String(w.socket.url).replace(/token=[^&]+/, 'token=*') : null,
    socketState: w.socket ? w.socket.readyState : null, hash: location.hash,
    tiles: t.$sessionTiles.get().map(x => ({ stored: x.storedSessionId, runtime: x.runtimeId, owner: x.ownerRoute })),
    runtimes: Object.entries(t.$sessionStates.get()).map(([k, v]) => [k, v.storedSessionId, v.busy, v.messages.length]) } })()"""


def diagnostics(leg, label: str) -> None:
    try:
        diag = leg.eval(DIAG)
        leg.record(f"diag_{label}", diag)
        (leg.out_dir / f"{leg.name}-diag-{label}.json").write_text(json.dumps(diag, indent=1), encoding="utf-8")
        leg.shot(f"diag-{label}")
    except Exception as exc:  # health: allow BLE001 -- diagnostics must never mask the original failure
        leg.record(f"diag_{label}_error", repr(exc))


def run(leg):
    recorder = _rec.Recorder(leg)
    try:
        _run(leg)
    except TimeoutError:
        diagnostics(leg, "timeout")
        raise
    finally:
        time.sleep(1.5)
        leg.record("video_frames", recorder.stop())


def _run(leg):
    leg.switch_machine("alpha")
    leg.dismiss_first_run()
    tag = f"r{int(time.time())}"
    main = new_chat(leg, f"main {tag}", answered=True)
    evict = new_chat(leg, f"evict {tag} [delay:8] [stream:1500:10]", answered=False)
    leg.eval(f"({SHIM})({json.dumps(evict)})")
    leg.eval(f"location.hash = {json.dumps('#/' + main)}")
    time.sleep(2)

    leg.wait_for(f"!!{row_point('evict ' + tag)}", 30, "evict row")
    mouse(leg, leg.eval(row_point(f"evict {tag}")), "right")
    time.sleep(0.6)
    leg.click("Open in new tab")
    leg.wait_for(f"{FOCUS}.then(f => f === {json.dumps(evict)})", 30, "evict tab focused")
    leg.eval("(async () => { const g = await import('/src/store/gateway.ts'); "
             "await g.activeGateway()?.request('commands.catalog', {}).catch(() => null); return true })()")
    leg.wait_for("!!window.__tw.socket", 30, "gateway socket captured")
    leg.wait_for(GAP_WATCH, 30, "replay-gap watch")

    leg.wait_for(f"{chat_text(evict)}.then(t => t.includes('w10 '))", 60, "evict stream started")
    submits_before = leg.eval("window.__tw.sent.filter(m => m === 'prompt.submit').length")
    leg.eval("(() => { window.__tw.redialBlocked = true; window.__tw.armed = true; window.__tw.socket.close(); return true })()")
    time.sleep(20)
    leg.eval("(() => { window.__tw.redialBlocked = false; return true })()")
    leg.wait_for("window.__tw.queued.length >= 1", 60, "the tab's snapshot answer held")
    leg.wait_for(GAP_WATCH, 30, "replay-gap watch on the new socket")
    leg.record("replay_gaps_for_tab", leg.eval(f"window.__tw.gaps.filter(s => s === {json.dumps(evict)}).length"))
    leg.shot("evict-tab-snapshot-held")

    twin_title, twin_answer = f"twin {tag}", f"beta-own-answer-{tag}"
    seed_twin(leg, evict, twin_title, twin_answer)
    leg.record("tab_closed_by", close_tab(leg, f"evict {tag}", evict))
    leg.wait_for(f"""(async () => {{ const t = await import('/src/store/session-states.ts');
      return !t.$sessionTiles.get().some(x => x.storedSessionId === {json.dumps(evict)}) }})()""", 15, "evict tab closed")

    leg.switch_machine("beta")
    leg.wait_for(f"!!{row_point(twin_title)}", 45, "twin row on beta")
    mouse(leg, leg.eval(row_point(twin_title)))
    leg.wait_for(f"{chat_text(evict)}.then(t => t.includes({json.dumps(twin_answer)}))", 45, "twin transcript shown")
    time.sleep(2)
    leg.shot("twin-before-late-answer")

    diagnostics(leg, "before_release")
    leg.record("late_answers_delivered", leg.eval("window.__tw.release()"))
    time.sleep(5)
    diagnostics(leg, "after_release")
    text = leg.eval(chat_text(evict)) or ""
    leg.record("twin_shows_own_answer", "yes" if twin_answer in text else "no")
    leg.record("twin_contaminated", "yes" if "w1499" in text or "w10 " in text else "no")
    leg.record("twin_flagged", leg.eval(NOTICE))
    leg.shot("twin-after-late-answer")

    leg.switch_machine("alpha")
    leg.wait_for(f"!!{row_point('main ' + tag)}", 45, "main row on alpha")
    mouse(leg, leg.eval(row_point(f"main {tag}")))
    time.sleep(3)
    main_text = leg.eval(chat_text(main)) or ""
    leg.record("main_answer_intact", "yes" if "done" in main_text else "no")
    leg.record("main_flagged", leg.eval(NOTICE))
    leg.shot("main-unaffected")

    resumes = leg.eval("window.__tw.resumes")
    leg.record("authoritative_reads", sum(1 for r in resumes if r["params"].get("omit_messages") is False))
    leg.record("prompts_resubmitted", leg.eval("window.__tw.sent.filter(m => m === 'prompt.submit').length") - submits_before)
