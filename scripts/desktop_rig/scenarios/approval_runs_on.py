"""Approval cards say where a command runs: the remote agent's machine vs this computer.

One chat with an agent on another machine. Turn 1 asks the agent to run a flagged command on its
own machine, turn 2 the same command on this computer (``device: "user"``, Execution on this
computer is On by default). Each turn's approval card is shot and Rejected, so nothing runs.
The rig's fake model makes the calls (``rig-tool-call:`` lines, scripts/desktop_rig/fake_provider.py).

Each leg requires ``RIG_MACHINE_<LEG>``: pair each app leg
with a machine running the same code, e.g.

    just desktop-rig up --leg l38base=origin/main --leg l38head=$PWD \\
        --machine "Main box=origin/main" --machine "Head box=HEAD"
    RIG_MACHINE_L38BASE="Main box" RIG_MACHINE_L38HEAD="Head box" just desktop-rig shoot \\
        scripts/desktop_rig/scenarios/approval_runs_on.py --expect "l38head.device_runs_on=device"
"""

import json
import os
import subprocess
import time
from pathlib import Path

from scripts.desktop_rig.scenarios.rig_recorder import Recorder

CARD = '[data-slot="tool-approval-card"]'
LINE = '[data-slot="tool-approval-runs-on"]'
FACTS = '[data-slot="tool-approval-boundary"]'
EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"


def _machine_homes(leg) -> list[Path]:
    return sorted((leg.out_dir.parent / "legs" / leg.name / "machines").glob("*/home/.hermes"))


def _manual_approvals(leg) -> None:
    """Every machine asks before a flagged command (the rig's fake model cannot be the smart judge)."""
    for home in _machine_homes(leg):
        config = home / "config.yaml"
        text = config.read_text(encoding="utf-8-sig")
        if "\napprovals:" not in text:
            config.write_text(text + "approvals:\n  mode: manual\n", encoding="utf-8")


def _docker_sandbox(leg) -> None:
    """Turn 1 runs in a Docker sandbox that mounts one synthetic folder read-only, network off.
    The card is Rejected, so the command never runs; the backend may still start the sandbox
    container while the card is up (it did in run 5e50aa), so remove the rig's containers after."""
    for home in _machine_homes(leg):
        config = home / "config.yaml"
        text = config.read_text(encoding="utf-8-sig")
        if "\nterminal:" not in text:
            data = home / "rig-sandbox-data"
            data.mkdir(exist_ok=True)
            config.write_text(text + f"terminal:\n  backend: docker\n  docker_volumes: ['{data}:/data:ro']\n"
                              "  docker_network: false\n  docker_run_as_host_user: true\n", encoding="utf-8")


def _rig_containers(leg) -> list[str]:
    """IDs of containers that mount this leg's synthetic sandbox folders (nothing else is touched)."""
    ids = subprocess.run(["docker", "ps", "-aq"], capture_output=True, encoding="utf-8", timeout=30, check=False).stdout.split()
    mine = []
    for cid in ids:
        mounts = subprocess.run(["docker", "inspect", "--format", "{{range .Mounts}}{{.Source}}\n{{end}}", cid],
                                capture_output=True, encoding="utf-8", timeout=30, check=False).stdout
        if any(str(home / "rig-sandbox-data") in mounts for home in _machine_homes(leg)):
            mine.append(cid)
    return mine


def _remove_rig_containers(leg) -> int:
    ids = _rig_containers(leg)
    if ids:
        subprocess.run(["docker", "rm", "-f", *ids], capture_output=True, timeout=120, check=False)
    return len(ids)


UNAVAILABLE_FIXTURE = {
    "availability": "unavailable", "host": "device",
    "mounts": {"scope": "device", "source": "configured"},
    "network": {"policy": "unrestricted", "source": "configured"},
}


def _unavailable_fixture_card(leg) -> dict:
    """LABELLED FIXTURE: a your-computer card whose boundary says unavailable, pushed through the
    real canonical-event adapter and prompt store of the running app (the rig cannot drop the
    Desktop device route mid-batch). It is Rejected like the rest; no gateway request backs it."""
    payload = json.dumps(UNAVAILABLE_FIXTURE)
    leg.eval(f"""(async () => {{
        const p = await import('/src/store/prompts.ts');
        const c = await import('/src/api/canonical-protocol.ts');
        const s = await import('/src/store/session.ts');
        const sid = s.$activeSessionId.get();
        p.setApprovalRequest({{ command: 'rm -rf ./rig-fixture-scratch', description: 'FIXTURE: computer not connected',
            sessionId: sid, ...p.approvalKindFields(c.canonicalPromptParams('approval', sid,
            {{ command: 'rm -rf ./rig-fixture-scratch', prompt_id: 'fixture', runs_on: 'device', boundary: {payload} }})) }});
        return sid }})()""")
    card = _card(leg, 30)
    card["notice"] = leg.eval("(document.querySelector('[data-slot=\"tool-approval-unavailable\"]')||{}).innerText || null")
    return card


def _key(leg, key, code, vk):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk)


def _send(leg, text):
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.5)
    _key(leg, "Enter", "Enter", 13)


def _card(leg, timeout=90):
    leg.wait_for(f"""(() => {{ const c = [...document.querySelectorAll('{CARD}')]
        .find(e => e.getBoundingClientRect().width > 0); return !!c }})()""", timeout, "an approval card")
    time.sleep(1.0)
    return leg.eval(f"""(() => {{ const c = [...document.querySelectorAll('{CARD}')]
        .find(e => e.getBoundingClientRect().width > 0); const l = c.querySelector('{LINE}');
        const f = c.querySelector('{FACTS}');
        return {{ text: c.innerText, runs_on: l ? l.getAttribute('data-runs-on') : null,
                  line: l ? l.innerText : null, facts: f ? f.innerText : null }} }})()""")


def _reject(leg):
    leg.click(selector=f"{CARD} [data-approval-deny]")
    leg.wait_for(f"!document.querySelector('{CARD}')", 30, "the card to leave")
    time.sleep(1.5)


def run(leg):
    key = f"RIG_MACHINE_{leg.name.upper()}"
    machine = os.environ.get(key)
    if not machine:
        raise ValueError(f"Set {key} to the remote machine for this leg before shooting")
    _manual_approvals(leg)
    _docker_sandbox(leg)
    recorder = Recorder(leg, "flow")  # continuous frames from entry through both cards
    try:
        _flow(leg, machine)
    finally:
        leg.record("video_frames", recorder.stop())
        leg.record("containers_removed", _remove_rig_containers(leg))


def _flow(leg, machine):
    leg.switch_machine(machine)
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    token = f"r{int(time.time())}"

    agent_cmd = {"name": "terminal", "arguments": {"command": f"rm -rf ./rig-{token}-scratch"}}
    _send(leg, f"{token} clean up the scratch folder on your machine\nrig-tool-call: {json.dumps(agent_cmd)}")
    agent = _card(leg)
    leg.record("agent_runs_on", agent["runs_on"])
    leg.record("agent_line", agent["line"])
    leg.record("agent_facts", agent["facts"])
    leg.shot("1-agent-machine-card")
    _reject(leg)

    device_cmd = {"name": "terminal", "arguments": {"command": f"rm -rf ./rig-{token}-scratch", "device": "user"}}
    _send(leg, f"{token} now the same on my computer\nrig-tool-call: {json.dumps(device_cmd)}")
    device = _card(leg)
    leg.record("device_runs_on", device["runs_on"])
    leg.record("device_line", device["line"])
    leg.record("device_facts", device["facts"])
    leg.shot("2-your-computer-card")
    _reject(leg)
    leg.shot("3-after-reject")

    # Rejected sandbox command: no container may exist for this leg's sandbox.
    leg.record("containers_after_reject", len(_rig_containers(leg)))

    # Approved harmless control in the same sandbox (existing local image only): it must still run.
    control = {"name": "terminal", "arguments": {"command": f"rm -rf ./rig-{token}-missing && echo control-{token}"}}
    _send(leg, f"{token} control in the sandbox\nrig-tool-call: {json.dumps(control)}")
    _card(leg)
    leg.shot("4-control-card")
    leg.click(selector=f"{CARD} [data-approval-run]")
    leg.wait_for(f"!document.querySelector('{CARD}')", 30, "the control card to leave")
    leg.wait_for(f"document.body.innerText.includes('control-{token}')", 240, "the control output")
    time.sleep(1.5)
    leg.shot("5-control-ran")
    leg.record("control_output_seen", True)
    leg.record("containers_after_approve", len(_rig_containers(leg)))

    fixture = _unavailable_fixture_card(leg)
    leg.record("fixture_unavailable_notice", fixture["notice"])
    leg.record("fixture_facts", fixture["facts"])
    leg.shot("6-FIXTURE-computer-unavailable")
    # The fixture has no gateway request to answer: clear it from the store instead of Rejecting.
    leg.eval("import('/src/store/prompts.ts').then(p => p.clearAllPrompts())")
    leg.wait_for(f"!document.querySelector('{CARD}')", 30, "the fixture card to leave")
