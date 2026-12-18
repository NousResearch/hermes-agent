"""Interactive code explainer: the composer shortcut, an inline trace with the failure path,
the outline fallback for an unsupported renderer, and the side-panel placement.

The rig's fake model answers with whatever ``<run>/fake_reply.md`` holds, so each turn here
plants the explainer fence it wants rendered. The failure toggle is proved local by the
model-request count staying flat while it is clicked:

    just desktop-rig shoot scripts/desktop_rig/scenarios/code_explainer_trace.py \\
        --expect "head.snippet_has_fence=True" \\
        --expect "head.snippet_kept_draft=True" \\
        --expect "head.failure_states=done,failed,skipped" \\
        --expect "head.toggle_model_requests=0" \\
        --expect "head.unsupported_outline=True" \\
        --expect "head.panel_rendered=True"
"""

import json
import time

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"

TRACE = {
    "title": "POST /login request trace",
    "renderer": "trace",
    "placement": "inline",
    "samples": [{"label": "request body", "value": '{"user": "ada", "password": "hunter2"}'}],
    "sources": [{"path": "README.md", "label": "project readme"}],
    "steps": [
        {"from": "Browser", "to": "API", "label": "POST /login", "detail": "JSON body over HTTPS", "source": 0},
        {"from": "API", "to": "DB", "label": "look up user by name",
         "failure": {"label": "401 Unauthorized", "detail": "password hash mismatch"}},
        {"from": "API", "to": "Browser", "label": "Set-Cookie: session=…"},
    ],
}


def _reply(leg, spec, lead="Here is the trace."):
    path = leg.out_dir.parent / "fake_reply.md"
    path.write_text(f"{lead}\n\n```explainer\n{json.dumps(spec, indent=1)}\n```\n", encoding="utf-8")


def _requests(leg):
    path = leg.out_dir.parent / "requests.jsonl"
    return len(path.read_text(encoding="utf-8-sig").splitlines()) if path.exists() else 0


def _key(leg, key, code, vk, text=None):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk,
                **({"text": text} if text and kind == "keyDown" else {}))
    time.sleep(0.3)


def _send(leg, text):
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.5)
    _key(leg, "Enter", "Enter", 13, "\r")


def _states(leg):
    return leg.eval("""[...document.querySelectorAll('[data-slot="aui_explainer-steps"]')].pop()
        ? [...[...document.querySelectorAll('[data-slot="aui_explainer-steps"]')].pop().children]
            .map(li => li.dataset.state).join(',') : null""")


def run(leg):
    _key(leg, "Escape", "Escape", 27)
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text="keep this draft")
    time.sleep(0.5)

    # 1. The output shortcut: + menu → Prompt snippets → Interactive request trace.
    # Target the composer's own + by its label: `.codicon-add` also matches "New chat tab".
    leg.click(selector='button[aria-label="Add files or links"]')
    leg.click("Prompt snippets…")
    leg.wait_text("Interactive request trace")
    leg.shot("snippets")
    # The snippet row's text is label + description, so find it by its label prefix.
    leg.eval("""[...document.querySelectorAll('[role="dialog"] button')]
        .find(b => b.innerText.trim().startsWith('Interactive request trace')).click()""")
    time.sleep(0.8)
    draft = leg.eval(f"{VISIBLE}.innerText")
    leg.record("snippet_has_fence", "```explainer" in (draft or "") and '"placement": "inline"' in (draft or ""))
    leg.record("snippet_kept_draft", (draft or "").startswith("keep this draft"))

    # 2. Inline trace: step through, then toggle the failure path with no model call.
    _reply(leg, TRACE)
    _send(leg, "trace the login request")
    leg.wait_for("!!document.querySelector('[data-slot=\"aui_explainer-card\"]')", 90, "the explainer card")
    time.sleep(1.0)
    leg.shot("inline-trace")
    before = _requests(leg)
    leg.click("Next step")
    leg.click("Next step")
    leg.record("happy_states", _states(leg))
    leg.click("Failure path")
    leg.record("failure_states", _states(leg))
    leg.shot("failure-path")
    leg.record("toggle_model_requests", _requests(leg) - before)

    # 3. Unsupported renderer → readable outline, nothing installed.
    _reply(leg, {**TRACE, "renderer": "atlas-genui"}, "Outline only.")
    _send(leg, "same trace, atlas renderer")
    leg.wait_for("!!document.querySelector('[data-slot=\"aui_explainer-unsupported\"]')", 90, "the outline fallback")
    leg.record("unsupported_outline", bool(leg.eval(
        "[...document.querySelectorAll('[data-slot=\"aui_explainer-outline\"]')].pop()?.innerText.includes('401 Unauthorized')")))
    leg.shot("unsupported-outline")

    # 4. Side-panel placement → artifact card → rail renders the same trace.
    _reply(leg, {**TRACE, "placement": "panel", "title": "Login trace (panel)"}, "Opened as a panel artifact.")
    _send(leg, "open it in the side panel")
    leg.wait_for("!![...document.querySelectorAll('[data-slot=\"aui_artifact-card\"]')].find(e => e.innerText.includes('Login trace (panel)'))", 90, "the panel artifact card")
    leg.eval("[...document.querySelectorAll('[data-slot=\"aui_artifact-card\"]')].find(e => e.innerText.includes('Login trace (panel)')).click()")
    time.sleep(2.0)
    leg.record("panel_rendered", bool(leg.eval(
        "document.querySelectorAll('[data-slot=\"aui_explainer-card\"]').length >= 3")))
    leg.shot("panel")
    (leg.out_dir.parent / "fake_reply.md").unlink(missing_ok=True)
