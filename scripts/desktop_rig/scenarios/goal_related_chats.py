"""Related chats for a tracked goal: open the other chat, come back, then lose one chat.

Each leg makes three real chats against the rig's fake model, titles them, and links two of them to
one tracked goal with the tree's own ``hermes_cli.goals.portfolio`` (the store ``hermes goals link``
writes). On the chat that is linked it shoots the composer status stack, clicks the other linked chat,
shoots it there, and clicks back. Then it deletes the second chat through the app's own delete call,
gives its exact title to the third (unlinked) chat, refocuses the window and shoots the section again:
the removed link must read Unavailable, and the chat that took its title must not appear.

    just desktop-rig shoot scripts/desktop_rig/scenarios/goal_related_chats.py \\
        --expect "head.section_on_a=True" --expect "head.reached_b=True" --expect "head.back_on_a=True" \\
        --expect "head.unavailable_after_delete=True" --expect "head.imposter_listed=False"

Every step also saves a numbered frame under ``<run>/shots/<leg>-frames/`` for an MP4 of the flow.
"""

import json
import os
import subprocess
import time
from pathlib import Path

SECTION = "[...document.querySelectorAll('[data-slot=\"status-section\"]')].find(e => e.innerText.startsWith('Related chats'))"
SECTION_TEXT = f"({SECTION})?.innerText ?? ''"
HASH_ID = "location.hash.slice(2).split('?')[0]"
TREE = Path(__file__).resolve().parents[3]


def _frame(leg, n=1, gap=0.35):
    folder = leg.out_dir / f"{leg.name}-frames"
    folder.mkdir(exist_ok=True)
    import base64
    for _ in range(n):
        index = len(list(folder.glob("*.png")))
        data = leg.cdp("Page.captureScreenshot", format="png")["data"]
        (folder / f"{index:04d}.png").write_bytes(base64.b64decode(data))
        time.sleep(gap)


def _home(leg) -> Path:
    return leg.out_dir.parent / "legs" / leg.name / "home"


def _hermes_py(leg, code: str) -> str:
    """Run *code* with this tree's interpreter against the LEG's home only (no inherited keys)."""
    home = _home(leg)
    env = {"HOME": str(home), "HERMES_HOME": str(home / ".hermes"), "PATH": os.environ.get("PATH", ""),
           "LANG": "C.UTF-8", "TMPDIR": str(leg.out_dir)}
    proc = subprocess.run([str(TREE / "scripts" / "run-in-hermes-env"), "python", "-c", code], cwd=TREE, env=env,
                          capture_output=True, text=True, timeout=180, check=False)
    if proc.returncode:
        raise RuntimeError(f"[{leg.name}] seed failed: {proc.stderr[-2000:]}")
    return proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""


def _send(leg, text: str) -> None:
    leg.wait_for("!!document.querySelector('[contenteditable=true], textarea')", 30, "composer")
    leg.eval("(() => { const e = document.querySelector('[contenteditable=true]') || document.querySelector('textarea');"
             " e.focus(); return true })()")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.5)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)
    time.sleep(1.5)
    if leg.eval("(document.querySelector('[contenteditable=true]')?.innerText || '').trim().length > 0"):
        leg.click(selector='button[aria-label="Send"]')  # Enter landed before the composer took focus
    leg.wait_for("(document.querySelector('[contenteditable=true]')?.innerText || '').trim() === ''", 30, "the send")


def _new_chat(leg, token: str) -> str:
    leg.goto("/")
    leg.assert_redesign_shell(timeout=120)
    for attempt in range(3):  # a cold leg can still be booting behind its welcome card
        try:
            leg.dismiss_first_run()
            break
        except RuntimeError:
            if attempt == 2:
                raise
            time.sleep(4)
    _send(leg, token)
    return leg.wait_for(f"(() => {{ const id = {HASH_ID}; return id && id.length > 8 ? id : null }})()", 60,
                        f"a chat for {token}")


def _open(leg, sid: str) -> None:
    leg.eval(f"location.hash = {json.dumps('#/' + sid + '?profile=default')}")
    leg.wait_for(f"{HASH_ID} === {json.dumps(sid)}", 20, f"route {sid}")
    time.sleep(1.5)


def _refocus(leg) -> None:
    leg.eval("window.dispatchEvent(new Event('focus'))")
    time.sleep(1.5)


def run(leg):
    is_head = not leg.name.endswith("base")
    token = f"r{int(time.time())}"
    chat_a = _new_chat(leg, f"plan {token}")
    chat_b = _new_chat(leg, f"flights {token}")
    chat_c = _new_chat(leg, f"packing {token}")
    goal = _hermes_py(leg, f"""
from hermes_state import SessionDB
from hermes_cli.goals import portfolio
db = SessionDB()
for sid, title in (({chat_a!r}, 'Plan the Lisbon trip {token}'), ({chat_b!r}, 'Book flights {token}'),
                   ({chat_c!r}, 'Packing list {token}')):
    db.set_session_title(sid, title)
db.close()
goal = portfolio.track('Lisbon in May {token}')
portfolio.link_session(goal.id, {chat_a!r})
portfolio.link_session(goal.id, {chat_b!r})
print(goal.id)
""")
    leg.record("goal_id", goal)

    _open(leg, chat_a)
    _refocus(leg)
    if is_head:
        leg.wait_for(f"({SECTION_TEXT}).includes('Book flights {token}')", 30, "related chats on chat A")
    time.sleep(2)
    leg.record("section_on_a", bool(leg.eval(f"!!({SECTION})")))
    leg.record("section_text_a", leg.eval(SECTION_TEXT))
    _frame(leg, 4)
    leg.shot("chat-a-related")
    if not is_head:
        return

    leg.click(selector=f'[data-related-chat="{chat_b}"]')
    _frame(leg, 2, gap=0.2)
    leg.wait_for(f"{HASH_ID} === {json.dumps(chat_b)}", 20, "chat B opened from the section")
    leg.wait_for(f"({SECTION_TEXT}).includes('Plan the Lisbon trip {token}')", 30, "related chats on chat B")
    leg.record("reached_b", True)
    leg.record("section_text_b", leg.eval(SECTION_TEXT))
    _frame(leg, 4)
    leg.shot("chat-b-related")

    leg.click(selector=f'[data-related-chat="{chat_a}"]')
    leg.wait_for(f"{HASH_ID} === {json.dumps(chat_a)}", 20, "back on chat A")
    leg.record("back_on_a", True)
    _frame(leg, 3)

    leg.eval(f"(async () => {{ const s = await import('/src/api/sessions.ts'); return s.deleteSession({chat_b!r}) }})()")
    _hermes_py(leg, f"""
from hermes_state import SessionDB
db = SessionDB()
print(db.set_session_title({chat_c!r}, 'Book flights {token}'))
db.close()
""")
    _refocus(leg)
    leg.wait_for(f"({SECTION_TEXT}).includes('Unavailable')", 30, "the removed link marked unavailable")
    time.sleep(1)
    text = leg.eval(SECTION_TEXT)
    leg.record("section_text_after_delete", text)
    leg.record("unavailable_after_delete", "Unavailable" in text)
    leg.record("imposter_listed", f"Book flights {token}" in text
               or bool(leg.eval(f"!!document.querySelector('[data-related-chat=\"{chat_c}\"]')")))
    before = leg.eval(HASH_ID)
    leg.click(selector=f'[data-related-chat-unavailable="{chat_b}"]')
    time.sleep(1)
    leg.record("unavailable_click_stayed", leg.eval(HASH_ID) == before)
    _frame(leg, 6)
    leg.shot("chat-a-removed-link")
