"""Try type and spacing on a browser comment before sending it (DEV-049).

Serves nothing itself: point ``PREVIEW_ADJUST_URL`` at a page you serve locally whose
``h1#title`` and ``button.plan`` exist and whose ``window.rerenderTitle()`` replaces the
heading with a fresh node (a framework rerender). The scenario opens that page in the
in-app browser, comments on the heading and the button, and records what each leg does:

    PREVIEW_ADJUST_URL=http://127.0.0.1:47391/ just desktop-rig shoot \\
        scripts/desktop_rig/scenarios/preview_comment_adjust.py \\
        --expect "head.has_adjust=True" --expect "head.cancel_restored=True" \\
        --expect "head.stale_flagged=True" --expect "head.fresh_node_untouched=True" \\
        --expect "head.composer_has_tried=True"

On a leg without the Adjust control it saves a plain comment and records
``has_adjust=False``. ``PREVIEW_ADJUST_VIDEO=<dir>`` records the page into ``<dir>/<leg>/``.
"""

import json
import os
import time
from pathlib import Path

WEBVIEW = "[...document.querySelectorAll('webview')].find(w => w.getBoundingClientRect().width > 0)"
CARD = "[data-annotate-card]"


def guest(leg, code: str):
    """Evaluate *code* inside the preview page."""
    return leg.eval(f"({WEBVIEW}).executeJavaScript({json.dumps(code)})")


def pick(leg, selector: str) -> None:
    """Trusted click on a guest element through the webview, scaled to the host's pixels."""
    rect = guest(leg, f"""(() => {{ const r = document.querySelector({json.dumps(selector)}).getBoundingClientRect();
        return [r.x + r.width / 2, r.y + r.height / 2, innerWidth] }})()""")
    box = leg.eval(f"(() => {{ const r = ({WEBVIEW}).getBoundingClientRect(); return [r.x, r.y, r.width] }})()")
    scale = box[2] / rect[2]
    leg._press([box[0] + rect[0] * scale, box[1] + rect[1] * scale])
    leg.wait_for(f"!!document.querySelector('{CARD}')", 20, f"the comment card for {selector}")
    leg.hold(0.8)


def type_into(leg, selector: str, text: str) -> None:
    leg.eval(f"(() => {{ const e = document.querySelector({json.dumps(selector)}); e.focus(); e.select(); return true }})()")
    leg.cdp("Input.insertText", text=text)
    leg.hold(0.6)


def heading_style(leg) -> dict:
    return guest(leg, """(() => { const h = document.getElementById('title');
        return { inline: h.getAttribute('style'), size: getComputedStyle(h).fontSize, text: h.textContent } })()""")


def escape(leg) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.hold(0.8)


def clear_composer(leg) -> None:
    """A re-shoot reuses the app, so drop an earlier take's comments from the draft first."""
    if not leg.eval("""(() => { const e = document.querySelector('[data-slot="composer-rich-input"]');
        if (!e) return false; e.focus(); return e.innerText.trim().length > 0 })()"""):
        return
    for key, code, mods in (("a", "KeyA", 2), ("Backspace", "Backspace", 0)):
        for kind in ("keyDown", "keyUp"):
            leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, modifiers=mods)
    leg.hold(0.5)


def run(leg):
    url = os.environ.get("PREVIEW_ADJUST_URL", "http://127.0.0.1:47391/")
    video = os.environ.get("PREVIEW_ADJUST_VIDEO")
    escape(leg)
    leg.goto("/")
    leg.dismiss_first_run()
    clear_composer(leg)
    leg.eval(f"""(async () => {{ const store = await import('/src/store/preview.ts');
        store.openPreview({{ kind: 'url', label: 'Plans demo', source: {json.dumps(url)}, url: {json.dumps(url)} }});
        return true }})()""")
    leg.wait_for(f"!!({WEBVIEW})", 60, "the preview webview")
    leg.wait_for(f"""(async () => {{ try {{ return await ({WEBVIEW}).executeJavaScript(
        "!!document.getElementById('title') && typeof window.rerenderTitle === 'function'") }}
        catch {{ return false }} }})()""", 60, "the demo page")
    guest(leg, "location.reload(); true")
    leg.wait_for(f"""(async () => {{ try {{ return await ({WEBVIEW}).executeJavaScript(
        "document.readyState === 'complete' && !!document.getElementById('title')") }} catch {{ return false }} }})()""",
                 60, "a fresh demo page")
    leg.hold(1.5)
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg)
    finally:
        if video:
            leg.record("video_frames", str(leg.stop_video()))


def _drive(leg) -> None:
    leg.click(selector='[aria-label="Annotate"]')
    leg.wait_for(f"(async () => {{ try {{ return await ({WEBVIEW}).executeJavaScript('!!window.__hermesAnnotate') }} "
                 "catch { return false } })()", 30, "the comment overlay")
    original = heading_style(leg)
    leg.record("original_size", original["size"])

    pick(leg, "#title")
    has_adjust = bool(leg.eval("!!document.querySelector('[data-annotate-adjust-toggle]')"))
    leg.record("has_adjust", has_adjust)
    leg.shot("1-picked")

    if not has_adjust:
        type_into(leg, f"{CARD} input", "Make the heading bigger")
        leg.click(selector=f"{CARD} button[type=submit]")
        _flush(leg, 1)

        return

    # Try a new font size live, then cancel and see the original.
    leg.click(selector="[data-annotate-adjust-toggle]")
    leg.wait_for("!!document.querySelector('[data-adjust-field=\"font-size\"]')", 10, "the Adjust panel")
    type_into(leg, '[data-adjust-field="font-size"]', "44px")
    tried = heading_style(leg)
    leg.record("tried_size", tried["size"])
    leg.hold(0.6)
    card = leg.eval(f"""(() => {{ const c = document.querySelector('{CARD}').parentElement.getBoundingClientRect();
        const w = ({WEBVIEW}).getBoundingClientRect(); return [c.top, c.bottom, w.top, w.width] }})()""")
    head = guest(leg, """(() => { const r = document.getElementById('title').getBoundingClientRect();
        return [r.top, r.bottom, innerWidth] })()""")
    scale = card[3] / head[2]
    top, bottom = card[2] + head[0] * scale, card[2] + head[1] * scale
    leg.record("card_clear_of_target", card[0] >= bottom or card[1] <= top)
    leg.record("card_height", round(card[1] - card[0]))
    leg.shot("2-tried-font-size")
    escape(leg)
    cancelled = heading_style(leg)
    leg.record("cancel_restored", cancelled["size"] == original["size"] and not cancelled["inline"])
    leg.shot("3-cancelled")

    # Adjust again, let the page rerender the heading, then try another value.
    pick(leg, "#title")
    leg.click(selector="[data-annotate-adjust-toggle]")
    leg.wait_for("!!document.querySelector('[data-adjust-field=\"font-size\"]')", 10, "the Adjust panel")
    type_into(leg, '[data-adjust-field="font-size"]', "40px")
    type_into(leg, '[data-adjust-field="letter-spacing"]', "-0.5px")
    leg.shot("4-second-adjustment")
    guest(leg, "window.rerenderTitle()")
    leg.hold(0.5)
    type_into(leg, '[data-adjust-field="font-size"]', "56px")
    leg.wait_for("document.querySelector('[data-annotate-adjust]')?.dataset.annotateAdjust === 'stale'", 10,
                 "the stale notice")
    leg.record("stale_flagged", True)
    fresh = heading_style(leg)
    leg.record("fresh_node_untouched", not fresh["inline"] and fresh["size"] == original["size"])
    leg.shot("5-stale")
    type_into(leg, f"{CARD} input", "Heading should be larger and tighter")
    leg.click(selector=f"{CARD} button[type=submit]")
    leg.hold(0.8)

    # A second element: color and padding on the button, saved and kept on screen.
    pick(leg, "button.plan")
    leg.click(selector="[data-annotate-adjust-toggle]")
    leg.wait_for("!!document.querySelector('[data-adjust-field=\"padding\"]')", 10, "the Adjust panel")
    type_into(leg, '[data-adjust-field="padding"]', "12px 22px")
    type_into(leg, '[data-adjust-field="color"]', "rgb(255, 236, 160)")
    type_into(leg, f"{CARD} input", "Roomier button")
    leg.shot("6-button-adjusted")
    leg.click(selector=f"{CARD} button[type=submit]")
    leg.hold(0.8)
    kept = guest(leg, "document.querySelector('button.plan').style.getPropertyValue('padding')")
    leg.record("saved_kept_on_page", kept == "12px 22px")
    leg.shot("7-saved")
    _flush(leg, 2)
    restored = guest(leg, "document.querySelector('button.plan').getAttribute('style')")
    leg.record("flush_restored_page", not restored)


def _flush(leg, count: int) -> None:
    label = "Add 1 comment" if count == 1 else f"Add {count} comments"
    leg.click(label)
    leg.wait_for("""(() => { const e = document.querySelector('[data-slot="composer-rich-input"]');
        return !!e && e.innerText.includes('Comment 1') })()""", 20, "the comments in the composer")
    leg.hold(1.0)
    text = leg.eval("""document.querySelector('[data-slot="composer-rich-input"]').innerText""")
    leg.record("composer_has_tried", "Tried in preview (not saved to any file)" in text)
    leg.record("composer_text", text[:1600])
    leg.shot("8-composer")
    # The draft scrolls to its end; show the first comment's lines too.
    leg.eval("""(() => { let e = document.querySelector('[data-slot="composer-rich-input"]');
        while (e) { e.scrollTop = 0; e = e.parentElement } return true })()""")
    leg.hold(0.6)
    leg.shot("9-composer-top")
    time.sleep(0.2)
