"""A fan-out whose tasks name phases: the composer's subagent stack, mid-run, later, and after a reconnect.

The rig's fake model answers a ``RIGPHASES`` turn with one ``delegate_task`` call of five tasks: four "Review"
tasks across three delivery groups and one "Publish" task, finishing after 4, 20, 20, 45 and 45 seconds
(fake_provider.py). Legs named in ``PHASE_LEGS`` (comma list) send the tasks with ``phase``; other legs send the
same tasks and groups without it (``RIGPHASES nophase``), since a build without phases refuses the field. Every
leg gets ``delegation.independent_completions: true`` and ``max_concurrent_children: 6`` in its home config.

    PHASE_LEGS=head just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/delegate_phase_progress.py \\
        --expect "head.phases_mid=Review · 1/4 done · 3 running · 0 waiting | Publish · 0/1 done · 1 running · 0 waiting" \\
        --expect "head.phases_after_reconnect=Review · 3/4 done · 1 running · 0 waiting | Publish · 0/1 done · 1 running · 0 waiting"
"""

import os
import time

STACK = '[data-slot="composer-subagents"]'
PHASE = '[data-slot="composer-subagent-phase"]'
EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
STATE = f"""(() => {{
  const stack = [...document.querySelectorAll('{STACK}')].find(e => e.getBoundingClientRect().width > 0);
  if (!stack) return null;
  const header = stack.querySelector('[aria-expanded]');
  return {{ expanded: header ? header.getAttribute('aria-expanded') : null,
            header: header ? header.innerText.split('\\n')[0] : null,
            phases: [...stack.querySelectorAll('{PHASE}')].map(e => e.innerText).join(' | '),
            rows: stack.querySelectorAll('[data-slot="status-row"], [role="button"][aria-expanded]').length }};
}})()"""
# Capture the gateway socket so the scenario can drop it like a network blip (not Vite's HMR socket).
SOCKET_SHIM = """(() => { if (window.__rigSockets) return true; window.__rigSockets = new Set();
  const send = WebSocket.prototype.send;
  WebSocket.prototype.send = function (...a) { if (String(this.url).includes('/api/ws')) window.__rigSockets.add(this);
    return send.apply(this, a) }; return true })()"""


def _configure(leg) -> None:
    path = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "config.yaml"
    text = path.read_text(encoding="utf-8-sig")
    if "\ndelegation:" not in f"\n{text}":  # the seed writes no delegation section; a re-shoot keeps the first
        path.write_text(f"{text.rstrip()}\ndelegation:\n  independent_completions: true\n  max_concurrent_children: 6\n",
                        encoding="utf-8")


def _send(leg, text: str) -> None:
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.5)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13,
                **({"text": "\r"} if kind == "keyDown" else {}))


def _expand(leg) -> dict:
    state = leg.eval(STATE) or {}
    if state.get("expanded") == "false":
        leg.eval(f"[...document.querySelectorAll('{STACK}')].find(e => e.getBoundingClientRect().width > 0)"
                 ".querySelector('[aria-expanded]').click()")
        time.sleep(0.5)
        state = leg.eval(STATE) or {}
    return state


def _wait_for_live(leg, count: int, timeout: float) -> dict:
    deadline, state = time.monotonic() + timeout, {}
    while time.monotonic() < deadline:
        state = _expand(leg)
        if state.get("header", "").startswith(f"{count} Subagent"):
            return state
        time.sleep(0.4)
    raise RuntimeError(f"stack never showed {count} live subagents (last {state})")


def run(leg):
    phased = leg.name in {n.strip() for n in os.environ.get("PHASE_LEGS", "").split(",") if n.strip()}
    _configure(leg)
    leg.assert_redesign_shell(timeout=120)
    leg.eval(SOCKET_SHIM)
    _send(leg, f"RIGPHASES{'' if phased else ' nophase'} r{int(time.time())} review the code, then publish")
    leg.wait_for(f"!!document.querySelector('{STACK}')", 90, "the subagent stack")

    state = _wait_for_live(leg, 4, 60)  # the parser review (its own delivery group) settled
    time.sleep(1.0)
    state = _expand(leg)
    leg.record("phases_mid", state.get("phases"))
    leg.record("header_mid", state.get("header"))
    leg.shot("phases-mid-run")

    state = _wait_for_live(leg, 2, 60)  # the lexer group's two reviews settled together
    time.sleep(1.0)
    state = _expand(leg)
    leg.record("phases_later", state.get("phases"))
    leg.shot("phases-later")

    # Drop the gateway socket; the app reconnects, re-reads the roster and may replay completions.
    leg.record("sockets_closed", leg.eval("(() => { let n = 0; for (const s of window.__rigSockets || []) "
                                          "{ if (s.readyState === 1) { s.close(); n++ } } return n })()"))
    time.sleep(8.0)
    state = _expand(leg)
    leg.record("phases_after_reconnect", state.get("phases"))
    leg.record("header_after_reconnect", state.get("header"))
    leg.shot("phases-after-reconnect")
