"""Ask Hermes on an error message that offers nothing else.

Turns a setting on while the agent's home folder is read-only, so the save really fails, and records what the
error offers. On a leg with the button it is pressed: one new chat, the error in its message box, nothing
sent, the words waiting in another chat still there. Then the gateway is stopped for real while an error is
up, and an error holding a key, a login and a home folder is raised by hand. The model is the rig's scripted one:

    just desktop-rig shoot scripts/desktop_rig/scenarios/ask_about_error.py \\
        --expect "main.button=False" --expect "head.button=True" --expect "head.sent_before_enter=0"
"""

import json
import os
import signal
import time
from pathlib import Path

from scripts.desktop_rig.scenarios.palette_ask_hermes import COMPOSER, FOCUSED, MESSAGES, SESSIONS, enter, send

TOAST = "[...document.querySelectorAll('.hermes-toast-region [role=alert]')].at(-1)"
ASK = f"[...(({TOAST})?.querySelectorAll('button') ?? [])].find(b => b.innerText.trim() === 'Ask Hermes')"
DRAFT = f"({COMPOSER})?.innerText.trim() ?? ''"
DISMISS = "document.querySelectorAll('[aria-label=\"Dismiss notification\"]').forEach(b => b.click())"
RAISE = "(async () => { (await import('/src/store/notifications.ts')).notifyError(new Error(%s), %s) })()"
SECRETS = (
    "HTTP 401 for https://omar:hunter2@git.example.com/repo\n"
    "Authorization: Bearer abcdef0123456789abcdef\n"
    "key sk-proj-AbCdEf0123456789xyz was refused\n"
    "see /home/omar/work/notes.txt and @file:/etc/passwd"
)


def home_of(leg) -> Path:
    # shots/ sits in the run folder, beside legs/<leg>/home.
    run = next(p for p in Path(leg.out_dir).resolve().parents if (p / "legs").is_dir())
    return run / "legs" / leg.name / "home" / ".hermes"


def press_ask(leg) -> str:
    known = leg.eval(FOCUSED)
    leg.wait_for(f"!!({ASK})", 10, "the button")
    leg.eval(f"(({ASK}).dataset.rigAsk = '1', 1)")
    leg.click(selector="[data-rig-ask]")
    leg.wait_for(f"{FOCUSED}.then(id => id && id !== {json.dumps(known)})", 30, "the new chat")
    leg.wait_for(f"({DRAFT}).length > 40", 15, "the draft")
    return leg.eval(FOCUSED)


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()
    leg.eval(DISMISS)
    home = home_of(leg)
    chat = send(leg, f"Plan the garden r{int(time.time())}")
    leg.dismiss_first_run()
    leg.click(selector='[data-slot="composer-rich-input"]')
    leg.cdp("Input.insertText", text="Unsent: ask about the tomatoes")
    time.sleep(1.5)

    leg.start_video(leg.out_dir / f"{leg.name}-flow")
    leg.goto("/settings?tab=config:voice")
    leg.wait_for("!!document.querySelector('[role=switch]:not([disabled])')", 60, "the settings")
    leg.hold(2)
    home.chmod(0o500)
    try:
        leg.click(selector="[role=switch]:not([disabled])")
        leg.wait_for(f"!!({TOAST})", 30, "the error")
        leg.hold(2)
    finally:
        home.chmod(0o700)
    leg.record("toast", leg.eval(f"({TOAST}).innerText"))
    leg.record("button", leg.eval(f"!!({ASK})"))
    leg.shot("settings-error")
    if not leg.eval(f"!!({ASK})"):
        leg.stop_video()
        leg.eval(DISMISS)
        return

    new = press_ask(leg)
    leg.hold(4)
    leg.record("draft", leg.eval(DRAFT))
    leg.record("sent_before_enter", len(leg.eval(MESSAGES % json.dumps(new))))
    leg.record("listed_before_enter", new in leg.eval(SESSIONS))
    leg.shot("new-chat-draft")
    leg.click(selector='[data-slot="composer-rich-input"]')
    enter(leg)
    leg.wait_for(f"{MESSAGES % json.dumps(new)}.then(m => m.some(([r, t]) => r === 'assistant' && t))", 60, "its reply")
    leg.hold(2)
    leg.stop_video()
    leg.record("sent_after_enter", [role for role, _ in leg.eval(MESSAGES % json.dumps(new))])
    leg.shot("after-enter")
    leg.goto(f"/{chat}")
    leg.wait_for(f"({DRAFT}).includes('tomatoes')", 20, "the first chat's words")
    leg.record("other_draft", leg.eval(DRAFT))

    leg.eval(RAISE % (json.dumps(SECRETS), json.dumps("Could not reach the repository")))
    press_ask(leg)
    text = leg.eval(DRAFT)
    leg.record("secret_draft", text)
    leg.record("secret_leaks", [w for w in ("omar", "hunter2", "abcdef0123", "AbCdEf", "@file:") if w in text])
    leg.record("secret_chips", leg.eval(f"({COMPOSER}).querySelectorAll('[data-ref-text]').length"))
    leg.shot("secrets-removed")

    leg.eval(RAISE % (json.dumps("The export stopped halfway"), json.dumps("Could not export")))
    leg.wait_for(f"!!({ASK})", 10, "the button")
    gateway = json.loads((home / "gateway.pid").read_text(encoding="utf-8-sig"))["pid"]
    os.kill(gateway, getattr(signal, "SIGKILL", signal.SIGTERM))
    leg.wait_for(f"!!({TOAST}) && !({ASK})", 20, "the button gone while disconnected")
    leg.record("offline_button", leg.eval(f"!!({ASK})"))
    leg.shot("offline")
    leg.wait_for(f"!!({ASK})", 120, "the button back")
    leg.record("reconnected_button", True)
    leg.eval(DISMISS)
