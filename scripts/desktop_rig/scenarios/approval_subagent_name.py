"""An approval card raised by a subagent says which one asked.

Two background subagents run at once; one needs approval for a command. The chat shows its card, then the
command is denied. The parent keeps its own turn busy meanwhile: a local chat has no approval channel for a
background child once the turn that started it has ended (approval/notify_lease.py), so no card would show. A control turn asks for the same command from the main agent, whose card names nobody:

    just desktop-rig up --leg main=origin/main --leg head=.
    just desktop-rig shoot scripts/desktop_rig/scenarios/approval_subagent_name.py \\
        --expect "main.child_line=None" --expect "head.child_line=Asked by subagent: Clean the build output" \\
        --expect "head.main_agent_line=None"
"""

import json
import time

COMMAND = "rm -rf ./rig-build-output"
EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
CARD = '[data-slot="tool-approval-card"]'
LINE = '[data-slot="tool-approval-requester"]'
RUN = {"name": "terminal", "arguments": {"command": COMMAND}}
LOOK = {"name": "terminal", "arguments": {"command": "sleep 20 && echo audited"}}
BUSY = {"name": "terminal", "arguments": {"command": "sleep 25"}}


def _manual(leg):
    config = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "config.yaml"
    text = config.read_text(encoding="utf-8-sig")
    if "\napprovals:" not in text:
        config.write_text(f"{text.rstrip()}\napprovals:\n  mode: manual\n", encoding="utf-8")


def _send(leg, text):
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.5)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13,
                **({"text": "\r"} if kind == "keyDown" else {}))


def _card(leg, key):
    leg.wait_for(f"!!document.querySelector('{CARD}')", 90, "the approval card")
    time.sleep(1.5)
    leg.record(f"{key}_line", leg.eval(f"document.querySelector('{CARD} {LINE}')?.innerText ?? null"))
    leg.record(f"{key}_card", leg.eval(f"document.querySelector('{CARD}').innerText"))
    leg.shot(key.replace("_", "-"))
    leg.click(selector=f"{CARD} [data-approval-deny]")
    leg.wait_for(f"!document.querySelector('{CARD}')", 30, "the card to leave")


def _task(goal, call):
    # The child's own scripted call rides in its context; the escaped colon keeps it out of the parent's.
    return {"goal": goal, "group": "rig", "context": f"rig-tool-call: {json.dumps(call)}"}


def run(leg):
    _manual(leg)
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    tasks = [_task("Audit the config files", LOOK), _task("Clean the build output", RUN)]
    call = json.dumps({"name": "delegate_task", "arguments": {"tasks": tasks}}).replace(
        "rig-tool-call:", "rig-tool-call\\u003a")
    _send(leg, f"r{int(time.time())} audit the configs and clean the build\nrig-tool-call: {call}\n"
          f"rig-tool-call: {json.dumps(BUSY)}")
    _card(leg, "child")
    time.sleep(25)  # the parent's busy command, then the children's result turn
    _send(leg, f"r{int(time.time())} now clean it yourself\nrig-tool-call: {json.dumps(RUN)}")
    _card(leg, "main_agent")
