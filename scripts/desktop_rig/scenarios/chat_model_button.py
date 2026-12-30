"""``::setting{key="model"}`` in a reply: a button that opens the model list for that one chat.

The model is picked with real clicks. The scenario then reads back which model the next request used, which
one a new chat uses, and whether ``config.yaml`` changed. The rig home needs a second model: seed a
``providers:`` entry listing ``atlas-large`` (the default) and ``atlas-mini`` before ``up``.

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/chat_model_button.py \\
        --only head --expect "head.models=['atlas-large', 'atlas-mini', 'atlas-large']" --expect "head.config_same=True"
"""

import json
import time

from scripts.desktop_rig.scenarios.chat_setting_card import script_turns, send

ASK = "Use a cheaper model"
TURNS = {ASK: 'Pick the one you want here:\n\n::setting{key="model"}'}
BUTTON = '[data-slot="chat-model"] button[aria-haspopup="menu"]'
ROW = "[data-model-picker-surface] [role=menuitem]"
IDLE = """(async () => { const s = await import('/src/store/session.ts'); const m = s.$messages.get()
    return !s.$busy.get() && m.length > %d && m[m.length - 1].role === 'assistant' })()"""


def home(leg):
    return leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"


def requested_models(leg) -> list[str]:
    log = leg.out_dir.parent / "requests.jsonl"
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8-sig").splitlines()] if log.exists() else []
    return [row["model"] for row in rows if row["tools"]]


def ask(leg, text: str) -> str:
    """Send *text*, wait for its reply, and return the model the request named."""
    before = len(requested_models(leg))
    count = leg.eval("(async () => (await import('/src/store/session.ts')).$messages.get().length)()")
    send(leg, text)
    leg.wait_for(IDLE % (count + 1), 90, f"the reply to {text!r}")
    time.sleep(1.5)
    return requested_models(leg)[before]


def pick(leg, model: str) -> None:
    leg.click(selector=BUTTON)
    leg.wait_for(f"[...document.querySelectorAll('{ROW}')].some(e => e.innerText.trim().startsWith('{model}'))", 30, model)
    time.sleep(0.6)
    leg.eval(f"[...document.querySelectorAll('{ROW}')].find(e => e.innerText.trim().startsWith('{model}')).dataset.rigPick = '1'")
    leg.click(selector="[data-rig-pick]")
    time.sleep(1.5)


def new_chat(leg) -> None:
    leg.goto("/")
    leg.dismiss_first_run()
    time.sleep(1.5)


def run(leg) -> None:
    script_turns(leg, TURNS)
    config = (home(leg) / "config.yaml").read_bytes()
    new_chat(leg)
    models = [ask(leg, ASK)]
    leg.record("button", leg.dom_text(BUTTON))
    leg.shot("1-reply")
    if not leg.records["button"]:
        return
    pick(leg, "Atlas Mini")
    leg.record("button_after", leg.dom_text(BUTTON))
    leg.shot("2-picked")
    models.append(ask(leg, "Hello again"))
    new_chat(leg)
    models.append(ask(leg, "Hello from a new chat"))
    leg.record("models", models)
    leg.record("config_same", (home(leg) / "config.yaml").read_bytes() == config)
