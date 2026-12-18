"""Approval card options menu: "Allow until my next message" (task-scoped approval).

Opens a chat, sends one message so the chat has a live session, then raises a command
approval card on it with the choices that leg's backend advertises for an ordinary
dangerous command (``tui_gateway.server._approval_request_payload``; main: once/session/
always/deny, head adds ``task``), opens the card's options menu and records its items:

    just desktop-rig shoot scripts/desktop_rig/scenarios/approval_task_scope.py \\
        --expect "main.task_item=False" --expect "head.task_item=True"

The card is raised from the renderer's own store (the rig's fake model never calls tools).
``APPROVAL_CHOICES_<LEG>`` (comma list) is the choices list that leg's backend builds; read it
from ``_approval_request_payload({"command": "x"})["choices"]`` in that leg's tree.
"""

import json
import os


def run(leg):
    choices = os.environ[f"APPROVAL_CHOICES_{leg.name.upper()}"].split(",")
    leg.record("backend_choices", ",".join(choices))
    leg.goto("/")
    leg.dismiss_first_run()
    leg.click(selector='[contenteditable="true"]', timeout=90)
    leg.cdp("Input.insertText", text="clean up the build folders")
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter", windowsVirtualKeyCode=13)
    leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter", windowsVirtualKeyCode=13)
    leg.wait_for("""(async () => { const s = await import('/src/store/session.ts');
        return !!s.$activeSessionId.get() })()""", 90, "a live session")
    leg.wait_text("done", 90)
    leg.eval(f"""(async () => {{
        const s = await import('/src/store/session.ts');
        const p = await import('/src/store/prompts.ts');
        p.setApprovalRequest({{
            command: 'rm -rf build dist', description: 'recursive delete', requestId: 'rig-task-scope',
            sessionId: s.$activeSessionId.get(), choices: {json.dumps(choices)}, allowPermanent: true }});
        return true }})()""")
    leg.wait_for("!!document.querySelector('[data-slot=\"tool-approval-card\"]')", 30, "the approval card")
    # The menu opens on pointer-down; the rig has no mouse, so this is a synthetic pointer event.
    leg.eval("""document.querySelector('[data-slot="tool-approval-card"] button[aria-label="More approval options"]')
        .dispatchEvent(new PointerEvent('pointerdown', {bubbles: true, button: 0, pointerType: 'mouse'}))""")
    leg.wait_for("!!document.querySelector('[role=\"menu\"]')", 15, "the options menu")
    items = leg.eval("[...document.querySelectorAll('[role=\"menu\"] [role=\"menuitem\"]')].map(e => e.innerText.trim())")
    leg.record("menu_items", " | ".join(items))
    leg.record("task_item", "Allow until my next message" in items)
    leg.shot("approval-menu")
