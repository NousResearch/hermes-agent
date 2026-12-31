"""Does a background job's wake that ends without a reply leave its thought on screen?

The first turn starts a background command and answers. Its completion wakes a second turn that thinks and
then says nothing (``empty``) or answers the silence marker (``marker``). A third shape does speak (``speaks``),
as the control. ``queued`` is ``empty`` for a job that ends while the first turn is still running. Records what each wake drew, live and after a reload:

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/silent_wake.py \\
        --expect "head.empty_live=0" --expect "head.marker_live=0" --expect "head.speaks_answer=True"
"""

import json
import os
import time

WAKES = {
    "empty": "{THOUGHT} ",
    "marker": "{THOUGHT} [SILENT] ",
    "speaks": "{THOUGHT} The nightly export finished.",
    # The job ends while the first turn still runs, so its wake is queued and starts the moment that turn ends.
    "queued": "{THOUGHT} ",
}
BUSY = "(async () => (await import('/src/store/session.ts')).$busy.get())()"
TEXT = "document.querySelector('[data-slot=\"aui_thread-viewport\"]')?.innerText ?? document.body.innerText"
MESSAGES = """(async () => {
  const { $messages } = await import('/src/store/session.ts');
  return JSON.stringify($messages.get().map(m => ({ id: m.id, role: m.role, hidden: !!m.hidden, interim: !!m.interim,
    parts: m.parts.map(p => p.type + ':' + String(p.text ?? p.toolName ?? '').slice(0, 60)) }))) })()"""


def _thoughts(leg, token: str) -> int:
    """Visible thought rows that carry this wake's thought."""
    return leg.eval(f"""[...document.querySelectorAll('[data-slot="aui_thinking-disclosure"]')]
      .filter(e => e.getClientRects().length > 0 && e.innerText.includes({json.dumps(token)})).length""")


def _run(leg, name: str) -> None:
    leg.eval("""(() => { if (window.__sockets) return 0; window.__sockets = new Set(); const send = WebSocket.prototype.send;
      WebSocket.prototype.send = function (d) { if (this.url.includes('/api/ws')) window.__sockets.add(this); return send.call(this, d) }; return 1 })()""")
    token = f"{name}{int(time.time())}"
    steps = WAKES[name].replace("THOUGHT", f"Nothing new to report {token}.")
    # The brackets are escaped so only the completion notice, which quotes the command, scripts the wake.
    command = f"sleep {2 if name == 'queued' else 6}; echo '[[steps: {steps}]]'"
    call = json.dumps({"name": "terminal", "arguments": {"command": command, "background": True, "notify": True}})
    if name == "queued":
        call += " rig-tool-call: " + json.dumps({"name": "terminal", "arguments": {"command": "sleep 12"}})
    leg.goto("/")
    leg.dismiss_first_run()
    leg.click(selector='[data-slot="composer-rich-input"]', timeout=60)
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="a", code="KeyA", modifiers=2, commands=["selectAll"])
    leg.cdp("Input.insertText", text="Run the export. rig-tool-call: " + call.replace("[[", "\\u005b\\u005b"))
    time.sleep(1)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)

    seen, deadline, quiet = 0, time.monotonic() + 90, 0.0
    while time.monotonic() < deadline:
        seen = max(seen, _thoughts(leg, token))
        woke = "Background Process" in leg.eval(TEXT) or seen
        busy = leg.eval(BUSY)
        quiet = 0.0 if busy or not woke else (quiet or time.monotonic())
        if quiet and time.monotonic() - quiet > 6:
            break
        time.sleep(0.15)
    leg.record(f"{name}_woke", bool(quiet))
    leg.record(f"{name}_peak", seen)
    leg.record(f"{name}_live", _thoughts(leg, token))
    leg.record(f"{name}_marker_text", "[SILENT]" in leg.eval(TEXT).split("Run the export", 1)[-1].replace(command, ""))
    leg.record(f"{name}_answer", leg.eval(TEXT).count("The nightly export finished.") > 1)
    leg.record(f"{name}_messages", leg.eval(MESSAGES))
    leg.shot(f"{name}-1-live")

    leg.eval("(() => { const n = window.__sockets?.size ?? 0; window.__sockets?.forEach(s => s.close()); return n })()")
    time.sleep(8)
    leg.record(f"{name}_reconnected", _thoughts(leg, token))
    here = leg.eval("location.hash.slice(1)")
    leg.goto("/")
    time.sleep(2)
    leg.goto(here)
    time.sleep(4)
    leg.record(f"{name}_returned", _thoughts(leg, token))

    leg.eval("window.__before = true; setTimeout(() => location.reload(), 300); 0")
    time.sleep(4)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            if leg.eval("!window.__before && document.body.innerText.includes('Run the export')"):
                break
        except RuntimeError:  # the old page's context went away mid-read
            pass
        time.sleep(0.5)
    time.sleep(5)  # the boot splash fades out over the already-rendered shell
    leg.record(f"{name}_reloaded", _thoughts(leg, token))
    leg.shot(f"{name}-2-reloaded")


def run(leg) -> None:
    only = [name for name in os.environ.get("RIG_SHAPES", "").split(",") if name]
    for name in only or WAKES:
        _run(leg, name)
