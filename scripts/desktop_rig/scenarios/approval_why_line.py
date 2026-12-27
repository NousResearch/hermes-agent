"""A command approval card says which policy asked and why no saved choice covered the command.

Sets the leg to Manual approvals with two saved command rules for ``chmod``, has the fake model ask
for ``chmod 777 deploy-out`` (covered by neither; a ``rig-tool-call:`` line, scripts/desktop_rig/fake_provider.py), shoots the approval card, then follows its
Safety settings link (head only) and denies the command:

    just desktop-rig up --leg l28base=origin/main --leg l28head=.
    just desktop-rig shoot --run <run> scripts/desktop_rig/scenarios/approval_why_line.py \\
        --expect "l28head.why_has_rule=True" --expect "l28head.safety_opened=True" \\
        --expect "l28head.rules_listed=True" --expect "l28base.why_has_rule=False"
"""

import json
import time

RULES = ["chmod 600 archive", "chmod 777 build*"]
COMMAND = "chmod 777 deploy-out"
EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
DENY = "[data-approval-deny]"
WHY = '[data-slot="tool-approval-why"]'


def _manual_with_rules(leg):
    config = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "config.yaml"
    text = config.read_text(encoding="utf-8-sig")
    if "\napprovals:" not in text:  # the rig seed sets neither key; JSON strings are valid YAML
        rules = "".join(f"\n  - {json.dumps(rule)}" for rule in RULES)
        config.write_text(f"{text.rstrip()}\napprovals:\n  mode: manual\ncommand_allowlist:{rules}\n", encoding="utf-8")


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
    _manual_with_rules(leg)
    token = f"r{int(time.time())}"
    call = {"name": "terminal", "arguments": {"command": COMMAND}}
    _send(leg, f"{token} change the deploy folder's mode\nrig-tool-call: {json.dumps(call)}")
    leg.wait_for(f"!!document.querySelector('{DENY}')", 90, "the approval card")
    time.sleep(1.5)
    why = leg.eval(f"document.querySelector('{WHY}')?.innerText ?? null")
    leg.record("why", why)
    leg.record("why_has_rule", bool(why) and "chmod 777 …" in why and "build" not in why and "chmod 600" not in why)
    leg.record("card_text", leg.eval(f"document.querySelector('{DENY}').closest('[data-slot]')?.parentElement?.innerText ?? null"))
    leg.shot("card")
    opened = False
    if why:
        leg.eval(f"[...document.querySelectorAll('{WHY} button')].pop().click()")
        time.sleep(2.5)
        opened = leg.eval("/Safety/.test(document.body.innerText)")
        # The saved command rules sit under the collapsed Advanced section.
        leg.eval("""[...document.querySelectorAll('button,summary,[role=button],[aria-expanded]')]
            .filter(e => /^Advanced\\b/.test(e.innerText.trim())).pop()?.click()""")
        time.sleep(1.5)
        leg.record("rules_listed", leg.eval("""document.body.innerText.includes('chmod 777 build*') ||
            [...document.querySelectorAll('input,textarea')].some(i => i.value.includes('chmod 777 build*'))"""))
        leg.eval("""(() => { const hit = [...document.querySelectorAll('input,textarea,li,div')]
            .find(e => (e.value || (e.children.length ? '' : e.innerText) || '').includes('chmod 777 build*'));
            hit?.scrollIntoView({block: 'center'}) })()""")
        time.sleep(0.8)
        leg.shot("safety")
        leg.eval("history.back()")
        time.sleep(1.5)
    leg.record("safety_opened", bool(opened))
    if leg.eval(f"!!document.querySelector('{DENY}')"):
        leg.eval(f"document.querySelector('{DENY}').click()")
