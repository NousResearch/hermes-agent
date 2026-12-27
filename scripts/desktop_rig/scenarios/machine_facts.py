"""What an agent on another machine is told about this computer, and the note on a saved SSH machine.

Needs a machine on this build and one on an older build, so an updated app is driven against an older
backend and the reverse (``up --leg main=origin/main --leg head=HEAD --machine "New box=HEAD" --machine
"Old box=origin/main"``). Records the stored prompt's User's computer lines and the device call's result per
machine, then edits an SSH machine in Settings and reads the note back.

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/machine_facts.py \\
        --expect "head.note_saved=Night builds" --expect "head.old_box_ran=True" --expect "main.new_box_ran=True"
"""

import glob
import json
import sqlite3
import time

NOTE = "Night builds"
CARD = "document.querySelector('[data-slot=device-consent-card]')"
INPUT = "[...document.querySelectorAll('input')].find(e => e.maxLength === 200 && e.checkVisibility())"


def _row(leg, sql: str, args: tuple):
    for path in glob.glob(str(leg.out_dir.parent / "legs" / leg.name / "machines" / "*" / "home" / ".hermes" / "state.db")):
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            if row := db.execute(sql, args).fetchone():
                return row[0]
    return None


def _until(read, what: str, timeout: float = 120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if (value := read()) is not None:
            return value
        time.sleep(0.5)
    raise TimeoutError(what)


def _reach(leg, machine: str) -> None:
    key = machine.lower().replace(" ", "_")
    token = f"{key}-r{int(time.time())}"
    leg.switch_machine(machine)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.click(selector='[data-slot="composer-rich-input"]', timeout=60)
    leg.cdp("Input.insertText", text=f"check this computer [[user-terminal: echo {token}]]")
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)

    def result():
        if leg.eval(f"!!{CARD}"):
            leg.click("Allow")
        return _row(leg, """SELECT t.content FROM messages a JOIN messages t
            ON t.session_id = a.session_id AND t.id > a.id AND t.role = 'tool'
            WHERE a.role = 'assistant' AND a.tool_calls LIKE ? ORDER BY t.id LIMIT 1""", (f"%{token}%",))

    leg.record(f"{key}_ran", token in _until(result, f"{leg.name}: device call on {machine}"))
    prompt = _row(leg, """SELECT COALESCE(p.prompt, s.system_prompt) FROM messages m JOIN sessions s ON s.id = m.session_id
        LEFT JOIN system_prompts p ON p.hash = s.system_prompt_hash
        WHERE m.role = 'assistant' AND m.tool_calls LIKE ? LIMIT 1""", (f"%{token}%",)) or ""
    leg.record(f"{key}_prompt", [line for line in prompt.splitlines()
                                 if line.startswith(("- User's computer:", "- Your machine:", "- OS:"))])


def _note(leg) -> None:
    leg.switch_machine(None)
    leg.eval("""(async () => { const c = window.hermesDesktop.connections; const list = await c.list();
        if (!list.connections.some(x => x.label === 'GPU box'))
          await c.save({ kind: 'ssh', label: 'GPU box', host: 'me@gpu-box.invalid', agentExec: true }) })()""")
    leg.goto("/settings?tab=gateway")
    leg.wait_text("GPU box", 60)
    leg.eval("""(() => { const title = [...document.querySelectorAll('[data-slot=connection-title]')]
          .find(e => e.innerText.includes('GPU box'));
        let row = title; while (!row.querySelector('button')) row = row.parentElement;
        const menu = [...row.querySelectorAll('button')].at(-1);
        menu.scrollIntoView({ block: 'center' }); menu.dataset.rigMenu = '1' })()""")
    leg.click(selector='[data-rig-menu="1"]')
    leg.click("Edit")
    time.sleep(1.5)
    leg.record("note_field", bool(leg.eval(f"!!{INPUT}")))
    if leg.records["note_field"]:
        leg.eval(f"(() => {{ const i = {INPUT}; i.scrollIntoView({{block: 'center'}}); i.focus(); i.select() }})()")
        leg.cdp("Input.insertText", text=NOTE)
        time.sleep(0.8)
    leg.shot("machine-editor")
    if leg.records["note_field"]:
        leg.click("Save connection")
        time.sleep(2)
    leg.record("note_saved", leg.eval("""(async () => (await window.hermesDesktop.connections.list())
        .connections.find(x => x.label === 'GPU box')?.description ?? null)()"""))


def run(leg) -> None:
    _note(leg)
    for machine in ("New box", "Old box"):
        _reach(leg, machine)
