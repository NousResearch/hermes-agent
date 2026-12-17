"""Opt-in "Allow in this project" on a command approval card (EDGE-022).

Parks two store-only command approval cards in the open chat (no gateway prompt, nothing runs):

- ``offered``: the gateway's choice list includes ``project`` and names a long project folder.
  Opens the card's options menu, picks "Allow in this project…" and records the confirm
  dialog's folder text (must be the WHOLE folder), whether any button in it holds focus (must
  not: no default selection), and a shot. The dialog is then cancelled; nothing is answered.
- ``no_root``: ``project`` is in the choice list but no folder is named. Records whether the
  menu offers the project item (must not).

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/approval_project_choice.py \\
        --expect "head.offered_root_full=True" --expect "head.offered_button_focused=False" \\
        --expect "head.no_root_offers_project=False"

Parking the cards through ``receiveApprovalRequest`` is setup, not the feature under test.
"""

import json
import time

ROOT = "/home/dev/work/" + "very-long-folder-name/" * 5 + "hermes-agent"
CHOICES = ["once", "session", "project", "always", "deny"]
SESSIONS = """(async () => (await import('/src/store/session.ts')).$sessions.get().map(r => r.id))()"""


def send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def escape(leg) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)


def open_chat(leg) -> str:
    """A chat of this run's own (found by id diff, never list position)."""
    known = set(leg.eval(SESSIONS))
    leg.goto("/")
    leg.dismiss_first_run()
    send(leg, f"approval project card r{int(time.time())}")
    leg.wait_for(f"{SESSIONS}.then(r => r.some(id => !{json.dumps(sorted(known))}.includes(id)))", 60, "chat listed")
    leg.wait_for("(async () => !!(await import('/src/store/session.ts')).$activeSessionId.get())()", 30, "chat active")
    return leg.eval("(async () => (await import('/src/store/session.ts')).$activeSessionId.get())()")


def park(leg, session_id: str, request_id: str, payload: dict) -> None:
    leg.eval(f"""(async () => {{ const p = await import('/src/store/prompts.ts');
      const raw = {json.dumps(payload)};
      await p.receiveApprovalRequest(null, {{ command: 'rm -rf build', description: 'recursive delete',
        choices: raw.choices, requestId: {json.dumps(request_id)}, sessionId: {json.dumps(session_id)},
        ...p.approvalProjectFields(raw) }});
      return true }})()""")
    leg.wait_for(f"!!document.querySelector('[data-request-id={json.dumps(request_id)}]')", 20, f"card {request_id}")


def clear(leg, session_id: str, request_id: str) -> None:
    leg.eval(f"""(async () => {{ const p = await import('/src/store/prompts.ts');
      p.clearApprovalRequest({json.dumps(session_id)}, {json.dumps(request_id)}); return true }})()""")


def open_menu(leg, request_id: str) -> None:
    leg.click(selector=f'[data-request-id="{request_id}"] [aria-label="More approval options"]')
    leg.wait_for("!!document.querySelector('[role=menu]')", 10, "options menu")


def run(leg) -> None:
    escape(leg)
    session_id = open_chat(leg)

    park(leg, session_id, "rig-project-offered", {"choices": CHOICES, "project_root": ROOT})
    open_menu(leg, "rig-project-offered")
    leg.shot("project-menu")
    leg.click(selector="[data-approval-project]")
    leg.wait_for("!!document.querySelector('[data-slot=tool-approval-project-root]')", 10, "project dialog")
    shown = leg.dom_text("[data-slot=tool-approval-project-root]")
    leg.record("offered_root_text", shown)
    leg.record("offered_root_full", shown == ROOT)
    leg.record(
        "offered_button_focused",
        leg.eval("""(() => { const d = document.querySelector('[role=dialog]'), a = document.activeElement;
          return !!(d && a && d.contains(a) && a.tagName === 'BUTTON') })()"""),
    )
    leg.shot("project-confirm")
    escape(leg)
    clear(leg, session_id, "rig-project-offered")

    park(leg, session_id, "rig-project-no-root", {"choices": CHOICES})
    open_menu(leg, "rig-project-no-root")
    leg.record("no_root_offers_project", bool(leg.eval("!!document.querySelector('[data-approval-project]')")))
    leg.shot("no-root-menu")
    escape(leg)
    clear(leg, session_id, "rig-project-no-root")
