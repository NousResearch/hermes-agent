"""The Inbox lists what waits for the user: a question nobody answered in time and a pending approval.

One chat asks a question and stops waiting after 15 s (``agent.clarify_waits`` keeps it), a second chat stops
on a command approval. Shoots the Inbox, then answers the question there and shoots the chat that asked:

    just desktop-rig up --leg main=origin/main --leg head=.
    just desktop-rig shoot --run <run> scripts/desktop_rig/scenarios/inbox_waiting.py \\
        --expect "main.waiting=0" --expect "head.waiting=2" --expect "head.chat_got_answer=True"
"""

import json
import time

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
ITEMS = "[...document.querySelectorAll('[data-slot=\"inbox-waiting-item\"]')]"
QUESTION = {"questions": [{"question": "Which region should the new server run in?",
                           "choices": ["Frankfurt", "Virginia", "Singapore"]}]}


def _config(leg):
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


def run(leg):
    _config(leg)
    _send(leg, "Set up the new server\nrig-tool-call: " + json.dumps({"name": "clarify", "arguments": QUESTION}))
    time.sleep(30)  # past the 15 s wait
    call = {"name": "terminal", "arguments": {"command": "chmod 777 deploy-out"}}
    _send(leg, "Open the deploy folder\nrig-tool-call: " + json.dumps(call))
    leg.wait_for("!!document.querySelector('[data-approval-deny]')", 90, "the approval card")
    leg.goto("/inbox")
    time.sleep(13)  # one poll of the open page
    leg.record("waiting", leg.eval(f"{ITEMS}.length"))
    leg.record("rows", leg.eval(f"{ITEMS}.map(e => e.innerText)"))
    leg.shot("inbox")
    if not leg.eval(f"{ITEMS}.length"):
        return
    leg.click("Frankfurt (Recommended)")
    leg.wait_for(f"{ITEMS}.length === 1", 30, "the answered question to leave the list")
    leg.shot("inbox-answered")
    leg.eval("[...document.querySelectorAll('a,button')].find(e => e.innerText.trim() === 'Chats').click()")
    time.sleep(3)
    leg.eval("[...document.querySelectorAll('a,button')].filter(e => e.innerText.trim().startsWith('Set up the new server')).pop().click()")
    time.sleep(4)
    leg.record("chat_got_answer", leg.eval(
        "document.body.innerText.includes('Reply to your question: Which region')"))
    leg.shot("chat")
