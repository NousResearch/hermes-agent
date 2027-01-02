"""``::setting{key="..."}``: a live Settings row in a reply, and a link instead for a safety key.

The scripted model turns read-aloud off with the real ``hermes config set`` and answers with the row; the
row is then clicked and ``config.yaml`` read back from disk. The second turn asks for ``approvals.mode``,
which must only ever be a link:

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/chat_setting_card.py \\
        --expect "head.disk_before_after=[False, True]" --expect "head.safety_controls=0"
"""

import json
import time

import hermes_yaml as yaml

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE_EDITOR = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
ROW = '[data-setting-key="voice.auto_tts"]'
SWITCH = f"{ROW} fieldset [role='switch']"

TURNS = {
    "Stop reading replies aloud": '> hermes config set voice.auto_tts false | Done, replies are no longer read '
                                  'aloud.\n\n::setting{key="voice.auto_tts"}',
    "Turn off command approvals": 'You can change that in Settings.\n\n::setting{key="approvals.mode"}',
}


def config_on_disk(leg, profile: str | None = None) -> dict:
    home = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"
    path = home / "profiles" / profile / "config.yaml" if profile else home / "config.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}


def script_turns(leg, turns: dict[str, str]) -> None:
    (leg.out_dir.parent / "steps.json").write_text(json.dumps(turns), encoding="utf-8")


def send(leg, text: str) -> None:
    leg.wait_for(f"!!{VISIBLE_EDITOR}", 90, "the composer")
    leg.eval(f"{VISIBLE_EDITOR}.focus()")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.8)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def run(leg) -> None:
    script_turns(leg, TURNS)
    leg.goto("/")
    leg.dismiss_first_run()
    send(leg, "Stop reading replies aloud")
    leg.wait_text("no longer read aloud", 120)
    time.sleep(3)
    leg.record("row", leg.dom_text(ROW))
    leg.shot("1-reply")
    if leg.records["row"]:
        before = config_on_disk(leg)["voice"]["auto_tts"]
        leg.click(selector=SWITCH)
        time.sleep(2.5)
        leg.record("disk_before_after", [before, config_on_disk(leg)["voice"]["auto_tts"]])
        leg.shot("2-clicked")

    send(leg, "Turn off command approvals")
    leg.wait_text("You can change that in Settings", 120)
    time.sleep(2)
    leg.record("safety_controls", leg.eval("document.querySelectorAll('[data-setting-key=\"approvals.mode\"]').length"))
    leg.record("safety_link", leg.dom_text('[data-slot="setting-link"]:not([data-setting-key] *)'))
    leg.shot("3-safety-key")
