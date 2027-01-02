"""The Inbox lists what waits for the user: a question nobody answered in time and a pending approval.

One chat asks a question and stops waiting after 15 s (``agent.clarify_waits`` keeps it), a second chat stops on
a command approval. Shoots the second chat (the sidebar's Inbox count, before the Inbox was ever opened), the
Inbox, and the chat that asked after its question was answered in the Inbox. On a tree without the list the last
shot is the same chat, which nothing continued. Last, a third chat asks to change ``AGENTS.md``: the Inbox cannot show
the change, so it offers Deny and Open chat only.

    just desktop-rig up --leg main=origin/main --leg head=.
    just desktop-rig shoot --run <run> scripts/desktop_rig/scenarios/inbox_waiting.py \\
        --expect "main.waiting=0" --expect "head.waiting=2" --expect "head.count=2" --expect "head.chat_got_answer=True" \\
        --expect "head.edit_buttons=['Deny', 'Open chat']"
"""

import json
import time

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
ITEMS = "[...document.querySelectorAll('[data-slot=\"inbox-waiting-item\"]')]"
COUNT = "document.querySelector('[data-nav-spot=\"inbox\"] .portal-nav-row-count')?.innerText ?? null"
SERVER, FOLDER = "Set up a server for the photo archive", "Share the release folder with the team"
RULES = "Switch the project rules to four spaces"
ANSWER = "(Reply to your question: Which region should the new server run in?)\nFrankfurt"
QUESTION = {"questions": [{"question": "Which region should the new server run in?",
                           "choices": ["Frankfurt", "Virginia", "Singapore"]}]}
# What the model does, by the exact message it answers (``fake_provider._step_script``).
STEPS = {
    SERVER: "rig-tool-call: " + json.dumps({"name": "clarify", "arguments": QUESTION})
    + " | I need the region before I can set the server up.",
    FOLDER: "rig-tool-call: " + json.dumps({"name": "terminal", "arguments": {"command": "chmod 777 release"}})
    + " | The team can use the release folder now.",
    ANSWER: "Frankfurt it is. I will set the server up there and move the photo archive over.",
}


def _config(leg):
    folder = leg.out_dir.parent / "legs" / leg.name / "website"
    folder.mkdir(exist_ok=True)
    (folder / "AGENTS.md").write_text("# Project rules\n\n- Use tabs for indentation.\n", encoding="utf-8")
    edit = {"mode": "replace", "path": str(folder / "AGENTS.md"), "old_string": "- Use tabs for indentation.",
            "new_string": "- Use four spaces for indentation."}
    steps = {**STEPS, RULES: "rig-tool-call: " + json.dumps({"name": "patch", "arguments": edit})
             + " | The project rules ask for four spaces now."}
    (leg.out_dir.parent / "steps.json").write_text(json.dumps(steps), encoding="utf-8")
    config = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "config.yaml"
    text = config.read_text(encoding="utf-8-sig")
    if "clarify_waits" not in text:
        text = text.replace("\nagent:\n", "\nagent:\n  clarify_timeout: 15\n  clarify_waits: true\n", 1)
        config.write_text(f"{text.rstrip()}\napprovals:\n  mode: manual\n  timeout: 600\n", encoding="utf-8")


def _send(leg, text):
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


def _open_first_chat(leg):
    leg.eval("[...document.querySelectorAll('a,button')].find(e => e.innerText.trim() === 'Chats').click()")
    time.sleep(3)
    leg.eval("[...document.querySelectorAll('a,button')]"
             f".filter(e => e.innerText.trim().startsWith({json.dumps(SERVER)})).pop().click()")
    time.sleep(5)


def run(leg):
    _config(leg)
    _send(leg, SERVER)
    time.sleep(30)  # past the 15 s wait
    _send(leg, FOLDER)
    leg.wait_for("!!document.querySelector('[data-approval-deny]')", 90, "the approval card")
    time.sleep(18)  # one poll of the waiting list
    leg.record("count", leg.eval(COUNT))
    leg.shot("1-count-from-a-chat")
    leg.goto("/inbox")
    time.sleep(3)
    leg.record("waiting", leg.eval(f"{ITEMS}.length"))
    leg.record("rows", leg.eval(f"{ITEMS}.map(e => e.innerText)"))
    leg.shot("2-inbox")
    if leg.records["waiting"]:
        leg.click("Frankfurt (Recommended)")
        leg.wait_for(f"{ITEMS}.length === 1", 30, "the answered question to leave the list")
    _open_first_chat(leg)
    leg.record("chat_got_answer", leg.eval("document.body.innerText.includes('Frankfurt it is.')"))
    leg.shot("3-chat-after")
    _send(leg, RULES)
    leg.wait_for("!!document.querySelector('[data-approval-deny]')", 90, "the file change card")
    time.sleep(1.5)
    leg.shot("4-file-change-card")
    leg.goto("/inbox")
    time.sleep(18)
    leg.record("edit_buttons", leg.eval(
        f"[...({ITEMS}.find(e => e.innerText.includes('AGENTS.md'))?.querySelectorAll('button') ?? [])].map(e => e.innerText)"))
    leg.shot("5-inbox-file-change")
