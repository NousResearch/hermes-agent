"""Audio and video clips in the composer: an OS drop of a video and an audio file, then a real turn.

Drops ``RIG_MEDIA_FILES`` (``:``-separated absolute paths) onto the composer through CDP's drag
data (real files, as Finder/Explorer hand them over), records each chip's ``data-kind`` and shoots
the composer. Legs whose name is in ``RIG_MEDIA_SEND`` (``,``-separated) then send
``RIG_MEDIA_QUESTION`` and wait for the reply (a real provider is configured in that leg's home),
recording the reply text and the sent turn's attachment row:

    RIG_MEDIA_FILES=/abs/clip.mp4:/abs/beeps.wav RIG_MEDIA_SEND=avhead \\
    just desktop-rig shoot scripts/desktop_rig/scenarios/composer_media_clips.py \\
        --expect "avhead.chip_kinds=video,audio" --expect "avmain.chip_kinds=file,file"
"""

import os
import time

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
CHIPS = '[data-slot="composer-attachment"]'
DEFAULT_QUESTION = (
    "Watch the video and listen to the audio file. 1) Which words appear in the video, in order? "
    "2) How many beeps are in the audio file, and which are high or low pitched? Answer in two short lines."
)


def _key(leg, key, code, vk, text=None):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk,
                **({"text": text} if text and kind == "keyDown" else {}))
    time.sleep(0.3)


def _drop(leg, files):
    box = leg.eval(f"(() => {{ const r = {VISIBLE}.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()")
    data = {"items": [], "files": files, "dragOperationsMask": 1}
    for kind in ("dragEnter", "dragOver", "drop"):
        leg.cdp("Input.dispatchDragEvent", type=kind, x=box[0], y=box[1], data=data)
        time.sleep(0.4)


def run(leg):
    files = [p for p in os.environ.get("RIG_MEDIA_FILES", "").split(":") if p]
    sending = leg.name in os.environ.get("RIG_MEDIA_SEND", "").split(",")
    question = os.environ.get("RIG_MEDIA_QUESTION", DEFAULT_QUESTION)

    _key(leg, "Escape", "Escape", 27)
    leg.goto("/")
    # A fresh home's welcome cards can land after the first dismissal and hide the composer.
    deadline = time.monotonic() + 60
    while not leg.eval(f"!!{VISIBLE}") and time.monotonic() < deadline:
        time.sleep(1.5)
        leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 10, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")

    _drop(leg, files)
    try:
        leg.wait_for(f"document.querySelectorAll('{CHIPS}').length >= {len(files)}", 20, "the clip chips")
    except TimeoutError:
        pass
    leg.record("chip_kinds", leg.eval(f"[...document.querySelectorAll('{CHIPS}')].map(c => c.dataset.kind).join(',')"))
    leg.record("chip_labels", leg.eval(f"[...document.querySelectorAll('{CHIPS}')].map(c => c.innerText.trim()).join(' | ')"))
    leg.record("draft_text", leg.eval(f"{VISIBLE}.innerText.trim()"))
    leg.eval(f"{VISIBLE}.focus()")
    leg.cdp("Input.insertText", text=question)
    time.sleep(0.8)
    leg.shot("composer")

    if not sending:
        return

    before = leg.eval("document.querySelectorAll('[data-role=\"assistant\"]').length")
    _key(leg, "Enter", "Enter", 13, "\r")
    last, stable_since, reply = None, time.monotonic(), ""
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        time.sleep(2)
        if not leg.eval(f"document.querySelectorAll('[data-role=\"assistant\"]').length > {before}"):
            continue
        reply = leg.eval("""(() => { const a = [...document.querySelectorAll('[data-role="assistant"]')];
            return a.length ? a[a.length - 1].innerText : '' })()""") or ""
        if reply != last:
            last, stable_since = reply, time.monotonic()
        elif reply.strip() and time.monotonic() - stable_since > 10:
            break
    leg.record("reply", reply.strip()[:600])
    leg.record("sent_attachments", leg.eval(
        "[...document.querySelectorAll('[data-slot=\"aui_user-message-attachments\"] audio, "
        "[data-slot=\"aui_user-message-attachments\"] video')].map(e => e.tagName.toLowerCase()).join(',')"))
    leg.record("user_bubble", leg.eval(
        "[...document.querySelectorAll('[data-slot=\"aui_user-message-root\"]')].map(e => e.innerText).join(' || ').slice(0, 600)"))
    leg.record("error_cards", leg.eval("document.querySelectorAll('[data-slot*=\"error\"], [role=\"alert\"]').length"))
    leg.shot("reply")
