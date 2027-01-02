"""A chat loses updates on a connection that stays healthy.

A long report streams in the background the whole time (unrelated traffic that keeps the socket
alive) and another chat runs a 45 s command (a normal quiet turn). Then, in the MAIN pane and again in
a chat opened as a TAB, two turns lose frames in the renderer, before the app reads them:

- ``whole``: every frame of the reply, its end included. The chat has only its question.
- ``end``: a tool call arrives, then the answer and the turn's end are lost.

A last streamed reply loses one line in its middle (``line``). Records, per case, the seconds from the
loss until the answer is on screen and until the chat stops working, with no reload; how often the
answer is shown; the ``session.events.since`` reads each chat cost; and, from the leg's own state.db and
the socket, that every question was sent and stored once.

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/live_catch_up.py \\
        --expect "head.main_whole_recovered=yes" --expect "head.tab_end_recovered=yes"
"""

import json
import sqlite3
import time
from pathlib import Path

#: Past main's own 45 s silent-turn check, so its result is measured too.
WATCH_S = 90
RECOVERED_S = 30
REPORT = "Write the long status report [[stream: 1600]]"
CHECK = "Run the slow check and tell me when it passes"
CASES = {
    "main_whole": ("How many moons does Mars have?", "Mars has two moons, Phobos and Deimos."),
    "main_end": ("Is the build folder clean?", "Yes, the build folder is clean."),
    "tab_whole": ("Which planet is the largest?", "Jupiter is the largest planet."),
    "tab_end": ("Are the notes backed up?", "Yes, the notes are backed up."),
}
STEPS = {
    CHECK: "Starting the check. > sleep 45 | The slow check passed.",
    "Say hello": "Hello there.",
    **{ask: (answer if name.endswith("whole") else f"Let me look. > echo looked | {answer}")
       for name, (ask, answer) in CASES.items()},
}

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => r.id) })()"""

# Drops inbound event frames before the app reads them: from the first `message.delta` carrying a rule's
# text, that session's events for `tailMs` more. Answers to requests always pass. Logs what is sent.
SHIM = """(() => {
  const s = window.__cu = { rules: [], dropped: [], submits: [], since: [] };
  const desc = Object.getOwnPropertyDescriptor(MessageEvent.prototype, 'data');
  const cache = new WeakMap();
  const drops = line => {
    let p; try { const f = JSON.parse(line); p = f.method === 'event' ? f.params : null } catch { return false }
    if (!p || !p.session_id || typeof p.seq !== 'number') return false;
    const now = Date.now();
    let rule = s.rules.find(r => r.sid === p.session_id && now < r.until);
    if (!rule) {
      rule = s.rules.find(r => !r.sid && p.type === 'message.delta' && line.includes(r.text));
      if (!rule) return false;
      rule.sid = p.session_id; rule.until = now + rule.tailMs;
    }
    s.dropped.push({ at: now, name: rule.name, seq: p.seq, type: p.type });
    return true;
  };
  Object.defineProperty(MessageEvent.prototype, 'data', { configurable: true, enumerable: desc.enumerable, get() {
    const raw = desc.get.call(this);
    if (typeof raw !== 'string' || !String(this.target?.url || '').includes('/api/ws')) return raw;
    if (!cache.has(this)) {
      const kept = s.rules.length ? raw.split('\\n').filter(line => !drops(line)) : [raw];
      cache.set(this, kept.length ? kept.join('\\n') : '{"jsonrpc":"2.0","method":"event","params":{"type":"rig.dropped"}}');
    }
    return cache.get(this);
  } });
  const send = WebSocket.prototype.send;
  WebSocket.prototype.send = function (data) {
    try {
      const f = JSON.parse(data);
      if (f.method === 'prompt.submit') s.submits.push(f.params.session_id);
      if (f.method === 'session.events.since') s.since.push(f.params.session_id);
    } catch {}
    return send.call(this, data);
  };
  return true;
})()"""


def store(expr: str) -> str:
    return f"(async () => {{ const t = await import('/src/store/session-states.ts'); {expr} }})()"


def runtime_of(chat: str) -> str:
    return store(f"return Object.entries(t.$sessionStates.get()).find(([, s]) => s.storedSessionId === {json.dumps(chat)})?.[0] ?? null")


def live(runtime: str) -> str:
    return store(f"return t.isLiveTurnAwaitingEvents(t.$sessionStates.get()[{json.dumps(runtime)}])")


def shown(text: str) -> str:
    """How often *text* is in the transcript on screen (hidden tabs stay mounted: skip them)."""
    return f"""[...document.querySelectorAll('[data-slot="aui_thread-viewport"]')]
      .filter(v => v.checkVisibility({{ visibilityProperty: true }}))
      .reduce((n, v) => n + v.innerText.split({json.dumps(text)}).length - 1, 0)"""


def send(leg, text: str) -> None:
    leg.wait_for("""(() => { const e = [...document.querySelectorAll('[contenteditable="true"]')]
      .find(e => e.checkVisibility({ visibilityProperty: true }) && e.getBoundingClientRect().width > 200);
      e?.focus(); return !!e })()""", 30, "the composer")
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def new_chat(leg, text: str) -> str:
    known = leg.eval(SESSIONS)
    leg.goto("/")
    time.sleep(1.5)
    send(leg, text)
    leg.wait_for(f"{SESSIONS}.then(ids => ids.some(id => !{json.dumps(known)}.includes(id)))", 60, f"{text!r} listed")
    chat = next(sid for sid in leg.eval(SESSIONS) if sid not in known)
    leg.wait_for(f"{runtime_of(chat)}.then(Boolean)", 60, f"{text!r} bound")
    return chat


def open_tab(leg, title: str, chat: str) -> None:
    """Sidebar row > Open in new tab, then wait until that chat has the focus."""
    point = leg.wait_for(f"""(() => {{ const e = [...document.querySelectorAll('[data-slot="row-button"]')]
      .find(e => e.getBoundingClientRect().width > 0 && e.innerText.includes({json.dumps(title)}));
      if (!e) return null; const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()""", 30, title)
    assert isinstance(point, list)
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="right", clickCount=1)
    time.sleep(0.6)
    leg.click("Open in new tab")
    leg.wait_for(f"""(async () => (await import('/src/store/session-focus.ts')).$focusedStoredSessionId.get()
      === {json.dumps(chat)})()""", 30, "the tab in front")


def arm(leg, name: str, text: str, tail_ms: int) -> None:
    rule = json.dumps({"name": name, "text": text, "tailMs": tail_ms})
    leg.eval(f"(() => {{ window.__cu.rules.push({rule}); return true }})()")


def lose_turn(leg, name: str, runtime: str) -> None:
    """Watch one turn whose answer is lost, from the loss until it is on screen and settled."""
    _, answer = CASES[name]
    lost = f"window.__cu.dropped.filter(d => d.name === {json.dumps(name)})"
    leg.wait_for(f"{lost}.some(d => d.type === 'message.complete')", 60, f"{name}: the turn's end lost")
    at = leg.eval(f"{lost}[0].at")
    seen_at = settled_at = None
    shot = False
    while True:
        elapsed = round((leg.eval("Date.now()") - at) / 1000, 1)
        if seen_at is None and leg.eval(shown(answer)):
            seen_at = elapsed
        if settled_at is None and not leg.eval(live(runtime)):
            settled_at = elapsed
        if not shot and elapsed >= RECOVERED_S:
            leg.shot(f"{name}-{RECOVERED_S}s-after-the-loss")
            shot = True
        if shot and (elapsed > WATCH_S or (seen_at is not None and settled_at is not None)):
            break
        time.sleep(0.5)
    done = [t for t in (seen_at, settled_at) if t is not None]
    leg.record(f"{name}_frames_lost", leg.eval(f"{lost}.length"))
    leg.record(f"{name}_answer_shown_after_s", seen_at)
    leg.record(f"{name}_stopped_working_after_s", settled_at)
    leg.record(f"{name}_recovered", "yes" if len(done) == 2 and max(done) <= RECOVERED_S else "no")
    leg.record(f"{name}_answer_times_shown", leg.eval(shown(answer)))


def lose_line(leg) -> str:
    """One line lost in the middle of a streamed reply, watched while the rest streams."""
    arm(leg, "line", "Line 40 of the long reply", 0)
    chat = new_chat(leg, "Read me the changelog [[stream: 60]]")
    leg.wait_for(shown("Line 44 of the long reply"), 60, "line 44")
    one = shown("@").replace('"@"', "`Line ${line} of the long reply`")
    text = f"[39, 40, 41].map(line => {one}).join('/')"
    leg.record("line_39_40_41_midstream", leg.eval(text))
    leg.shot("line-lost-midstream")
    leg.wait_for(shown("Line 60 of the long reply"), 60, "line 60")
    leg.wait_for(f"{live(leg.eval(runtime_of(chat)))}.then(v => !v)", 60, "the changelog settled")
    leg.record("line_39_40_41_at_the_end", leg.eval(text))
    return chat


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    run_dir = Path(leg.out_dir).parent
    (run_dir / "steps.json").write_text(json.dumps(STEPS), encoding="utf-8")
    leg.eval(SHIM)

    report = new_chat(leg, REPORT)
    chats = {"report": report}
    tab = chats["tab"] = new_chat(leg, "Say hello")
    leg.wait_for(shown("Hello there."), 60, "the tab chat's first answer")
    check = chats["check"] = new_chat(leg, CHECK)
    check_runtime, check_started = leg.eval(runtime_of(check)), time.monotonic()
    leg.wait_for(shown("Starting the check."), 60, "the slow check running")

    for name in ("main_whole", "main_end"):
        ask, answer = CASES[name]
        arm(leg, name, answer, 3000)
        chats[name] = new_chat(leg, ask)
        lose_turn(leg, name, leg.eval(runtime_of(chats[name])))
        if name == "main_whole":
            state = "working" if leg.eval(live(check_runtime)) else "finished"
            leg.record("check_state", f"{state} {time.monotonic() - check_started:.0f}s after it started")

    open_tab(leg, "Say hello", tab)
    for name in ("tab_whole", "tab_end"):
        ask, answer = CASES[name]
        arm(leg, name, answer, 3000)
        send(leg, ask)
        lose_turn(leg, name, leg.eval(runtime_of(tab)))
    chats["line"] = lose_line(leg)

    since = leg.eval("window.__cu.since")
    leg.record("reads", {name: since.count(leg.eval(runtime_of(chat)) or chat) for name, chat in chats.items()})
    for name, needle in (("check", "The slow check passed."), ("report", "Line 100 of the long reply")):
        leg.goto(f"/{chats[name]}")
        leg.wait_for(shown(needle), 60, name)
        time.sleep(3)
        leg.record(f"{name}_answer_times_shown", leg.eval(shown(needle)))
    leg.shot("report-untouched")

    submits = leg.eval("window.__cu.submits.length")
    asked = 5 + len(CASES) - 1  # the report, hello, the check, the changelog and the four lost turns
    leg.record("prompts_sent_more_than_once", submits - asked)
    db = sqlite3.connect(f"file:{run_dir}/legs/{leg.name}/home/.hermes/state.db?mode=ro", uri=True)
    rows = db.execute("select session_id, role, content from messages where role in ('user', 'assistant')").fetchall()
    db.close()
    leg.record("stored_questions", {name: sum(r == "user" and c == ask for _, r, c in rows) for name, (ask, _) in CASES.items()})
    leg.record("stored_answers", {name: sum(r == "assistant" and answer in (c or "") for _, r, c in rows)
                                  for name, (_, answer) in CASES.items()})
