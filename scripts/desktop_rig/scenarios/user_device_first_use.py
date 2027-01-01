"""A remote agent's first reach for this computer: asked once, then remembered.

Needs a remote machine (``up --machine "Box=HEAD"``). On it, the fake model answers a message ending in
``[[user-terminal: <command>]]`` with ``terminal(device="user")``. Each leg forgets the agent's saved
answer, then:

1. a new chat reaches for this computer: is a first-use card shown? (Allow it) did the command run here?
2. a second chat: does it run without asking?
3. the answer is forgotten again, a new chat reaches, and the user says Don't allow: what does the agent read?
4. a chat started after that: what does the agent read, and what does the agent's switch say?

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/user_device_first_use.py \\
        --expect "head.card_first=True" --expect "head.card_second=False" --expect "head.saved_after_deny=off"
"""

import glob
import json
import sqlite3
import time
from pathlib import Path

MACHINE = "Box"
CARD = "[...document.querySelectorAll('[data-slot=\"device-consent-card\"]')].filter(e => e.getBoundingClientRect().width > 0)"

AGENT = f"""(async () => {{ const c = await import('/src/store/connections.ts');
  const hit = c.$connectionsRegistry.get().connections.find(x => x.label === {json.dumps(MACHINE)});
  return {{ connectionId: hit.id, profile: 'default' }} }})()"""


def _db(leg) -> Path:
    found = glob.glob(str(leg.out_dir.parent / "legs" / leg.name / "machines" / "*" / "home" / ".hermes" / "state.db"))
    if not found:
        raise RuntimeError(f"[{leg.name}] no state.db for {MACHINE}")
    return Path(found[0])


def _tool_result(leg, token: str, timeout: float = 90) -> str:
    """The stored ``terminal`` result of the call whose command carries *token* (the agent's view)."""
    deadline = time.monotonic() + timeout
    while True:
        with sqlite3.connect(f"file:{_db(leg)}?mode=ro", uri=True) as db:
            row = db.execute(
                """SELECT t.content FROM messages a JOIN messages t
                     ON t.session_id = a.session_id AND t.id > a.id AND t.role = 'tool'
                   WHERE a.role = 'assistant' AND a.tool_calls LIKE ? ORDER BY t.id LIMIT 1""",
                (f"%{token}%",)).fetchone()
        if row:
            return row[0] or ""
        if time.monotonic() >= deadline:
            raise TimeoutError(f"[{leg.name}] no tool result for {token}")
        time.sleep(0.5)


def _forget(leg) -> None:
    leg.eval(f"""(async () => {{ const u = await import('/src/store/user-device.ts');
        await u.forgetUserDeviceAgent(await {AGENT}) }})()""")


def _saved(leg):
    """The agent's saved answer (``unset``: none saved)."""
    return leg.eval(f"""(async () => {{ const u = await import('/src/store/user-device.ts');
        const st = await u.loadUserDevice(); const a = await {AGENT};
        return st ? (st.agents[JSON.stringify([a.connectionId, a.profile])] ?? 'unset') : null }})()""")


def _reach(leg, label: str) -> str:
    """Start a new chat on MACHINE that reaches for this computer; returns the command's token."""
    token = f"{label}-r{int(time.time())}"
    leg.goto("/")
    leg.dismiss_first_run()
    leg.click(selector='[data-slot="composer-rich-input"]', timeout=60)
    leg.cdp("Input.insertText", text=f"check this computer [[user-terminal: echo {token}]]")
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter", windowsVirtualKeyCode=13)
    leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter", windowsVirtualKeyCode=13)
    return token


def _card_or_result(leg, token: str, timeout: float = 90) -> bool:
    """True once a first-use card is up; False once the call finished without one."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if leg.eval(f"{CARD}.length > 0"):
            return True
        try:
            _tool_result(leg, token, timeout=0.5)
            return False
        except TimeoutError:
            pass
    raise TimeoutError(f"[{leg.name}] neither a card nor a result for {token}")


ROW = """[...document.querySelectorAll('*')].filter(e => e.children.length < 8 && e.getBoundingClientRect().width > 0
  && e.querySelector('[data-slot="user-device-mode"]')).sort((a, b) => a.innerText.length - b.innerText.length)
  .map(e => e.innerText.trim()).find(t => t.includes('This computer')) ?? null"""


def _agent_page(leg, name: str) -> None:
    """The agent's Overview: its This computer row (switch state and line under it)."""
    href = leg.eval(f"""(async () => {{ const r = await import('/src/app/agent-settings/agent-page-route.ts');
        const q = await import('/src/app/agent-settings/overview-queries.ts'); const a = await {AGENT};
        return r.agentPageHref(q.agentRouteOwner(a.connectionId, a.profile), {{ kind: 'overview' }}) }})()""")
    leg.goto(href)
    leg.wait_for("!!document.querySelector('[data-slot=\"user-device-mode\"]')", 60, "This computer switch")
    time.sleep(1.5)
    leg.record(f"{name}_switch", leg.eval("document.querySelector('[data-slot=\"user-device-mode\"]').getAttribute('aria-checked')"))
    leg.record(f"{name}_row", leg.eval(ROW))
    leg.eval("document.querySelector('[data-slot=\"user-device-mode\"]').scrollIntoView({block: 'center'})")
    time.sleep(0.8)
    leg.shot(name)


def run(leg) -> None:
    leg.switch_machine(MACHINE)
    _forget(leg)
    leg.record("saved_before", _saved(leg))
    _agent_page(leg, "page-before")

    # 1. First reach: the card (head) or a run straight away (main).
    first = _reach(leg, "first")
    leg.record("card_first", _card_or_result(leg, first))
    if leg.records["card_first"]:
        leg.record("card_text", leg.eval(f"{CARD}[0].innerText"))
        leg.shot("first-reach-card")
        leg.click("Allow")
    leg.record("result_first", _tool_result(leg, first)[:400])
    leg.record("saved_after_allow", _saved(leg))
    time.sleep(2)
    leg.shot("after-allow")
    _agent_page(leg, "page-after-allow")

    # 2. Second chat: no question.
    second = _reach(leg, "second")
    leg.record("card_second", _card_or_result(leg, second))
    leg.record("result_second", _tool_result(leg, second)[:400])

    # 3. Asked again (answer forgotten); Don't allow.
    _forget(leg)
    third = _reach(leg, "deny")
    leg.record("card_deny", _card_or_result(leg, third))
    if leg.records["card_deny"]:
        leg.click("Don’t allow")
    leg.record("result_deny", _tool_result(leg, third)[:400])
    leg.record("saved_after_deny", _saved(leg))
    time.sleep(2)
    leg.shot("after-deny")

    # 4. A chat started after the no.
    after = _reach(leg, "after")
    leg.record("card_after", _card_or_result(leg, after))
    leg.record("result_after", _tool_result(leg, after)[:400])

    _agent_page(leg, "page-after-deny")
