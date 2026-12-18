"""A busy chat loses updates on a connection that stays healthy.

Three chats run at once on the local machine: BUSY streams a long reply (unrelated traffic that
keeps the socket alive), QUIET thinks for 30 s before answering (quiet computation), and FINAL
answers with a unique word. The renderer's gateway socket then loses FINAL's turn end: its
``message.complete`` frame and every later FINAL frame for 1.5 s are removed from the inbound
socket data before the app reads them, so nothing after them reveals the loss. Records when
FINAL stops showing as working, whether QUIET was ever flagged, how many replay reads each chat
cost and that nothing was resubmitted.

Part two loses one update in the MIDDLE of a streamed reply (CHUNK's ``w60``) while the owner's
answer to the catch-up read is slowed by 4 s on the wire, and records whether the chat says it is
catching up and whether the missing word lands in order.

QUIET's own catch-up state is read from ``$sessionCatchUps`` for its runtime (not from whichever
notice is on screen), and QUIET's turn end is dropped too once its 30 s of silence is over, so a
quiet turn must neither be flagged while it thinks nor lose its late final. Each chat's reply count
and settle time are recorded. A second CDP socket records the window continuously
(``<run>/shots/<leg>-video/``).

    just desktop-rig shoot scripts/desktop_rig/scenarios/live_catch_up.py \\
        --expect "head.final_recovered_within_20s=yes" --expect "head.quiet_flagged=no"
"""

import importlib.util
import json
import time
from pathlib import Path

_spec = importlib.util.spec_from_file_location("rig_recorder", Path(__file__).with_name("rig_recorder.py"))
assert _spec and _spec.loader
_rec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rec)

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

NOTICE = """(() => { const n = [...document.querySelectorAll('[data-slot="session-catch-up"]')]
  .filter(n => n.getBoundingClientRect().width > 0); return n.length ? n[0].innerText : null })()"""

SHIM = """(() => {
  const s = (window.__cu = window.__cu || {});
  s.rules = []; s.dropped = []; s.sent = []; s.since = []; s.sinceDelayMs = 0; s.tail = null;
  if (s.installed) return true;
  s.installed = true;
  const desc = Object.getOwnPropertyDescriptor(MessageEvent.prototype, 'data');
  const cache = new WeakMap();
  const sidOf = line => (line.match(/"session_id":"([^"]+)"/) || [])[1];
  Object.defineProperty(MessageEvent.prototype, 'data', { configurable: true, enumerable: desc.enumerable, get() {
    const raw = desc.get.call(this);
    const url = String((this.target && this.target.url) || '');
    if (typeof raw !== 'string' || !url.includes('/api/ws')) return raw;
    if (cache.has(this)) return cache.get(this);
    const kept = [];
    for (const line of raw.split('\\n')) {
      const now = Date.now();
      if (s.tail && now < s.tail.until && sidOf(line) === s.tail.sid) {
        s.dropped.push({ at: now, rule: 'tail', seq: (line.match(/"seq":(\\d+)/) || [])[1] }); continue;
      }
      const rule = s.rules.find(r => r.remaining > 0 && r.all.every(t => line.includes(t)));
      if (rule) {
        rule.remaining -= 1;
        s.dropped.push({ at: now, rule: rule.name, seq: (line.match(/"seq":(\\d+)/) || [])[1] });
        if (rule.tailMs) s.tail = { sid: sidOf(line), until: now + rule.tailMs };
        continue;
      }
      kept.push(line);
    }
    const out = kept.length ? kept.join('\\n') : '{"jsonrpc":"2.0","method":"event","params":{"type":"rig.dropped"}}';
    cache.set(this, out);
    return out;
  } });
  const send = WebSocket.prototype.send;
  WebSocket.prototype.send = function (data) {
    try {
      const f = JSON.parse(data);
      if (f && f.method) {
        s.sent.push(f.method);
        if (f.method === 'session.events.since') {
          s.since.push({ at: Date.now(), sid: f.params && f.params.session_id });
          if (s.sinceDelayMs > 0) { const sock = this; setTimeout(() => send.call(sock, data), s.sinceDelayMs); return; }
        }
      }
    } catch {}
    return send.call(this, data);
  };
  return true;
})()"""


def runtime_of(chat: str) -> str:
    return f"""(async () => {{ const t = await import('/src/store/session-states.ts');
      const hit = Object.entries(t.$sessionStates.get()).find(([, s]) => s.storedSessionId === {json.dumps(chat)});
      return hit ? hit[0] : null }})()"""


def live_of(runtime: str) -> str:
    return f"""(async () => {{ const t = await import('/src/store/session-states.ts');
      return t.isLiveTurnAwaitingEvents(t.$sessionStates.get()[{json.dumps(runtime)}]) }})()"""


def catching_up(runtime: str) -> str:
    """Whether *runtime* itself is in the catch-up store (false on a build without the store)."""
    return f"""(async () => {{ try {{ const c = await import('/src/store/session-catch-up.ts');
      return c.$sessionCatchUps.get().has({json.dumps(runtime)}) }} catch {{ return false }} }})()"""


def replies_of(runtime: str) -> str:
    return f"""(async () => {{ const t = await import('/src/store/session-states.ts');
      const s = t.$sessionStates.get()[{json.dumps(runtime)}];
      return s ? s.messages.filter(m => m.role === 'assistant').length : 0 }})()"""


def text_of(runtime: str) -> str:
    return f"""(async () => {{ const t = await import('/src/store/session-states.ts');
      const s = t.$sessionStates.get()[{json.dumps(runtime)}];
      return s ? JSON.stringify(s.messages.filter(m => m.role === 'assistant').map(m => m.parts)) : '' }})()"""


def send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def start_chat(leg, text: str) -> str:
    """Send *text* in a new chat; return its stored id once listed and its turn is bound."""
    known = {sid for sid, _ in leg.eval(SESSIONS)}
    leg.goto("/")
    time.sleep(1.5)
    send(leg, text)
    leg.wait_for(f"{SESSIONS}.then(r => r.some(([id]) => !{json.dumps(sorted(known))}.includes(id)))", 60, f"{text!r} listed")
    chat = next(sid for sid, _ in leg.eval(SESSIONS) if sid not in known)
    leg.wait_for(f"{runtime_of(chat)}.then(Boolean)", 60, f"{text!r} bound")
    return chat


class Video:
    """Kept for the per-poll frame calls; the continuous recorder runs beside it."""

    def __init__(self, leg):
        self.leg, self.n = leg, 0

    def frame(self) -> None:
        self.n += 1


def part_one(leg, tag: str, video: Video) -> None:
    busy = start_chat(leg, f"busy {tag} [stream:900:30]")
    quiet_word = f"quiet-{tag}"
    quiet = start_chat(leg, f"quiet {tag} [delay:30] [say:{quiet_word}]")
    quiet_rule = json.dumps({"name": "quiet", "all": ['"type":"message.complete"', quiet_word], "remaining": 1, "tailMs": 1500})
    leg.eval(f"(() => {{ window.__cu.rules.push({quiet_rule}); return true }})()")
    word = f"final-{tag}"
    rule = json.dumps({"name": "final", "all": ['"type":"message.complete"', word], "remaining": 1, "tailMs": 1500})
    leg.eval(f"(() => {{ window.__cu.rules.push({rule}); return true }})()")
    submitted_before = leg.eval("window.__cu.sent.filter(m => m === 'prompt.submit').length")
    final = start_chat(leg, f"final {tag} [say:{word}]")
    started = time.monotonic()
    rt = {name: leg.eval(runtime_of(chat)) for name, chat in (("busy", busy), ("quiet", quiet), ("final", final))}

    timeline, settled_at, quiet_settled_at, quiet_flagged_at = [], None, None, None
    shots = {8: "final-lost-8s", 22: "final-22s"}
    quiet_dropped = "window.__cu.dropped.filter(d => d.rule === 'quiet').length"
    while time.monotonic() - started < 75:
        t = round(time.monotonic() - started, 1)
        final_live = leg.eval(live_of(rt["final"]))
        notice = leg.eval(NOTICE)
        quiet_live = leg.eval(live_of(rt["quiet"]))
        quiet_lost = leg.eval(quiet_dropped) > 0
        if quiet_flagged_at is None and quiet_live and not quiet_lost and leg.eval(catching_up(rt["quiet"])):
            quiet_flagged_at = t
        if settled_at is None and not final_live and leg.eval("window.__cu.dropped.length") > 0:
            settled_at = t
        if quiet_settled_at is None and quiet_lost and not quiet_live:
            quiet_settled_at = t
        timeline.append([t, final_live, quiet_live, quiet_lost, notice])
        video.frame()
        for at, name in list(shots.items()):
            if t >= at:
                leg.shot(name)
                del shots[at]
        if settled_at is not None and quiet_settled_at is not None:
            break
        time.sleep(0.5)

    since = leg.eval("window.__cu.since")
    leg.record("final_dropped_frames", leg.eval("window.__cu.dropped.filter(d => d.rule !== 'quiet').length"))
    leg.record("quiet_dropped_frames", leg.eval(quiet_dropped))
    leg.record("final_settled_after_s", settled_at)
    leg.record("final_recovered_within_20s", "yes" if settled_at is not None and settled_at <= 20 else "no")
    leg.record("final_reply_shown", "yes" if word in (leg.eval(text_of(rt["final"])) or "") else "no")
    leg.record("quiet_flagged", "yes" if quiet_flagged_at is not None else "no")
    leg.record("quiet_flagged_at_s", quiet_flagged_at)
    leg.record("quiet_finished", "no" if leg.eval(live_of(rt["quiet"])) else "yes")
    leg.record("quiet_settled_after_s", quiet_settled_at)
    leg.record("quiet_reply_shown", "yes" if quiet_word in (leg.eval(text_of(rt["quiet"])) or "") else "no")
    leg.record("replies", {name: leg.eval(replies_of(rt[name])) for name in rt})
    leg.record("since_reads", {name: sum(1 for r in since if r["sid"] == rt[name]) for name in rt})
    leg.record("prompts_resubmitted", leg.eval("window.__cu.sent.filter(m => m === 'prompt.submit').length") - submitted_before - 1)
    leg.record("timeline_final", timeline[::4])
    # A background chat keeps no live transcript: open each recovered chat and count its final on screen.
    for name, chat, needle in (("quiet", quiet, quiet_word), ("final", final, word)):
        leg.eval(f"location.hash = {json.dumps('#/' + chat)}")
        time.sleep(3)
        count = leg.eval(f"(() => document.body.innerText.split({json.dumps(needle)}).length - 1)()")
        stored = dict(leg.eval(SESSIONS)).get(chat)
        leg.record(f"{name}_final_on_screen", count)
        leg.record(f"{name}_stored_messages", stored)
        leg.shot(f"{name}-reopened")


def part_two(leg, tag: str, video: Video) -> None:
    leg.eval("""(() => { window.__cu.rules.push({ name: 'mid', all: ['"type":"message.delta"', '"w60 "'], remaining: 1 });
      window.__cu.sinceDelayMs = 4000; return true })()""")
    chunk = start_chat(leg, f"chunk {tag} [stream:150:40]")
    runtime = leg.eval(runtime_of(chunk))
    started = time.monotonic()
    notices, gap_seen, shot = [], False, False
    while time.monotonic() - started < 20:
        t = round(time.monotonic() - started, 1)
        notice = leg.eval(NOTICE)
        text = leg.eval(text_of(runtime)) or ""
        if "w61 " in text and "w60 " not in text:
            gap_seen = True
        if notice:
            notices.append([t, notice])
        video.frame()
        if not shot and (notice or gap_seen):
            leg.shot("chunk-during-gap")
            shot = True
        if not leg.eval(live_of(runtime)) and t > 3:
            break
        time.sleep(0.5)
    leg.eval("window.__cu.sinceDelayMs = 0")
    text = leg.eval(text_of(runtime)) or ""
    leg.record("chunk_notice", notices[0][1] if notices else None)
    leg.record("chunk_notice_seconds", len(notices) / 2)
    leg.record("chunk_gap_visible_midstream", "yes" if gap_seen else "no")
    leg.record("chunk_final_in_order", "yes" if "w59 w60 w61 " in text.replace('","', "") else "no")
    leg.shot("chunk-after")


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    tag = f"r{int(time.time())}"
    leg.eval(SHIM)
    # Any request lets the shim see the gateway socket before the first chat.
    leg.eval("(async () => { const g = await import('/src/store/gateway.ts'); "
             "await g.activeGateway()?.request('commands.catalog', {}).catch(() => null); return true })()")
    video, recorder = Video(leg), _rec.Recorder(leg)
    try:
        part_one(leg, tag, video)
        part_two(leg, tag, video)
    finally:
        time.sleep(1.5)
        leg.record("video_frames", recorder.stop())
