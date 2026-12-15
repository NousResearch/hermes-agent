"""Sidebar search: why a chat matched, and a search one agent could not answer.

Run with one extra machine so the window searches two agents:

    just desktop-rig up --leg base=origin/main --leg head=$PWD --machine "Beta box=HEAD"
    just desktop-rig shoot scripts/desktop_rig/scenarios/sidebar_search_why_matched.py \\
        --expect "head.marks=quokka" --expect "head.markup_parsed=False" --expect "head.failed_names=Beta box"

1. Starts a chat whose first message holds a per-run word plus literal HTML and FTS markers, then
   renames it so the word is only in the message. Searching the word records the row's excerpt,
   its bold words, and whether any markup in the message became DOM.
2. Stops this leg's Beta box machine (its own recorded rig PIDs), searches again, records the
   failure line, presses Retry, then changes the query and records that no row from the
   previous query is shown as a hit for the new one.

The whole run is recorded from the renderer's own screencast into ``<run>/shots/<leg>-flow/``.
"""

import base64
import json
import os
import signal
import time
from pathlib import Path

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

SEARCH_INPUT = """[...document.querySelectorAll('.portal-sidebar input')]
  .find(e => e.getBoundingClientRect().width > 0 && /search/i.test(e.getAttribute('aria-label') || ''))"""

ROW = """(() => { const item = [...document.querySelectorAll('.portal-session-item')]
  .find(e => e.getBoundingClientRect().width > 0 && e.innerText.includes(%s));
  if (!item) return null;
  const ex = item.querySelector('[data-slot="session-search-excerpt"]');
  return { text: item.innerText, excerpt: ex ? ex.textContent : null,
    marks: ex ? [...ex.querySelectorAll('mark')].map(m => m.textContent) : [],
    markup_parsed: !!item.querySelector('b, img, script') } })()"""

ALERT = """(() => { const a = document.querySelector('.portal-sidebar [role="alert"]');
  return a ? a.innerText : '' })()"""


def install_recorder(leg, out: Path) -> None:
    """Wrap ``leg.cdp`` so screencast frames that arrive between replies are saved and acked."""
    out.mkdir(parents=True, exist_ok=True)
    frames: list[tuple[float, str]] = []
    leg._frames = frames
    original_recv = leg._ws.recv

    def recv(timeout=None):
        while True:
            raw = original_recv(timeout=timeout)
            msg = json.loads(raw)
            if msg.get("method") != "Page.screencastFrame":
                return raw
            params = msg["params"]
            path = out / f"f{len(frames):05d}.jpg"
            path.write_bytes(base64.b64decode(params["data"]))
            frames.append((params["metadata"]["timestamp"], path.name))
            # Acks use their own id range: ``leg.cdp`` is waiting on its own reply id.
            leg._ws.send(json.dumps({"id": 10_000_000 + len(frames), "method": "Page.screencastFrameAck",
                                     "params": {"sessionId": params["sessionId"]}}))

    leg._ws.recv = recv
    leg.cdp("Page.startScreencast", format="jpeg", quality=85, everyNthFrame=1)


def hold(leg, seconds: float) -> None:
    """Keep the socket read while the screen settles, so frames keep landing."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        leg.eval("1")
        time.sleep(0.1)


def finish_recorder(leg, out: Path) -> None:
    leg.cdp("Page.stopScreencast")
    frames = leg._frames
    lines = []
    for i, (ts, name) in enumerate(frames):
        lines.append(f"file '{name}'")
        nxt = frames[i + 1][0] if i + 1 < len(frames) else ts + 1.0
        lines.append(f"duration {max(0.02, nxt - ts):.3f}")
    if frames:
        lines.append(f"file '{frames[-1][1]}'")
    (out / "frames.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    leg.record("frames", len(frames))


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
    leg.wait_for(f"{SESSIONS}.then(r => r.some(([id]) => !{json.dumps(sorted(known))}.includes(id)))", 60, "chat listed")
    chat = next(sid for sid, _ in leg.eval(SESSIONS) if sid not in known)
    leg.wait_for(f"{SESSIONS}.then(r => r.some(([id, n]) => id === {json.dumps(chat)} && n >= 2))", 60, "answered")
    return chat


def search(leg, text: str) -> None:
    if not leg.eval(f"!!{SEARCH_INPUT}"):
        leg.click(selector='.portal-sidebar button[aria-label="Search chats"]')
    leg.wait_for(f"!!{SEARCH_INPUT}", 20, "the search field")
    leg.eval(f"(() => {{ const i = {SEARCH_INPUT}; i.focus(); i.select(); return true }})()")
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Backspace", code="Backspace", windowsVirtualKeyCode=8)
    leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Backspace", code="Backspace", windowsVirtualKeyCode=8)
    leg.cdp("Input.insertText", text=text)


def stop_beta(leg) -> None:
    """Stop only this leg's Beta box processes, by the PIDs this rig run recorded."""
    run_dir = Path(leg.out_dir).parent
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8-sig"))
    for proc in state["procs"]:
        if proc["name"].startswith(f"{leg.name}-m1-beta-box-"):
            try:
                os.kill(proc["pid"], getattr(signal, "SIGKILL", signal.SIGTERM))
            except ProcessLookupError:
                pass


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    tok = f"{int(time.time()) % 100000}"
    word = f"quokka{tok}"
    chat = new_chat(leg, f"Check the {word} rollout. Literal <b>bold</b> and >>>markers<<< stay text.")
    title = f"Weekly sync {tok}"
    leg.eval(f"(async () => (await import('/src/api/sessions.ts')).renameSession({json.dumps(chat)}, {json.dumps(title)}))()")
    leg.goto("/")
    time.sleep(2)

    flow = Path(leg.out_dir) / f"{leg.name}-flow"
    install_recorder(leg, flow)
    hold(leg, 1.0)
    search(leg, word)
    leg.wait_for(f"!!{ROW % json.dumps(title)}", 30, "the renamed chat as a hit")
    hold(leg, 2.5)
    row = leg.eval(ROW % json.dumps(title))
    leg.record("excerpt", row["excerpt"])
    leg.record("marks", ",".join(row["marks"]))
    leg.record("markup_parsed", row["markup_parsed"])
    leg.assert_redesign_shell()
    leg.shot("why-matched")

    stop_beta(leg)
    search(leg, f"{word} rollout")
    # An unreachable machine takes about a minute to refuse; give either build the same 150 s.
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline and not leg.eval(f"{ALERT}.length > 0"):
        hold(leg, 1.0)
    leg.record("pending_after_wait", leg.eval("!!document.querySelector('.portal-sidebar [aria-busy=\"true\"]')"))
    hold(leg, 1.0)
    alert = leg.eval(ALERT)
    leg.record("alert", alert)
    leg.record("failed_names", "Beta box" if "Beta box" in alert else "")
    leg.assert_redesign_shell()
    leg.shot("one-agent-offline")

    retry = leg.eval("""(() => { const b = [...document.querySelectorAll('.portal-sidebar [role="alert"] button')]
      .find(e => /retry/i.test(e.innerText)); if (b) { b.click(); return true } return false })()""")
    leg.record("retry_offered", bool(retry))
    hold(leg, 3.0)
    leg.record("alert_after_retry", leg.eval(ALERT))

    # A new query while the Retry is still out: wait past the Retry's own refusal (~1 min) so a
    # late answer for the old query would have landed by the time the rows are read.
    other = f"zebra{tok}"
    search(leg, other)
    hold(leg, 70.0)
    leg.record("old_hit_under_new_query", bool(leg.eval(ROW % json.dumps(title))))
    leg.record("alert_under_new_query", leg.eval(ALERT))
    leg.shot("new-query-no-old-hits")
    finish_recorder(leg, flow)
