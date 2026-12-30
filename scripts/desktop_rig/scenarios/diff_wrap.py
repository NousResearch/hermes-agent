"""Wrap lines in the diff views: Review, the file preview's Diff view, version history and the chat card.

Edits a Markdown file with long lines through the fake model, then measures each view with the shared
"Wrap lines" preference off and on (a leg without the button records only the off state), reloads the
window, and finds a match inside a wrapped row of a 6,000-line diff:

    just desktop-rig shoot scripts/desktop_rig/scenarios/diff_wrap.py \\
        --expect "main.has_toggle=False" --expect "head.has_toggle=True" \\
        --expect "head.after_reload=True" --expect "head.find_visible=True" --expect "head.copy_same=True" \\
        --expect "head.near_top_held=True" --expect "head.resize_held=True"
"""

import json
import shutil
import subprocess
import time

from scripts.desktop_rig.paths import RUN_PREFIX, socket_dir
from scripts.desktop_rig.scenarios.approval_why_line import _send

PROSE = "Water the beds, check the seedlings and write down what changed since the last visit. "
LINK = "https://example.com/" + "garden/planting-guide-for-the-greenhouse-" * 7
BEFORE = f"# Garden notes\n\n{PROSE * 3}\n\n- short item\n- another item\n\n{PROSE * 2}\n"
ASK = "Update the garden notes: we start with the greenhouse now, and add the link to the planting guide."
ANSWER = "The notes now start with the greenhouse and link to the planting guide."
OLD, NEW = PROSE * 3, "Start with the greenhouse. " + PROSE * 4 + LINK
TOGGLE = 'button[aria-label="Wrap lines"]'
VISIBLE = "e => e.checkVisibility({visibilityProperty: true}) && e.getBoundingClientRect().width > 0"

# The scroller is the panel itself on the chat card, its first child in the windowed views.
MEASURE = """(() => {
  const panel = [...document.querySelectorAll('ROOT [data-slot="file-diff-panel"]')].find(VISIBLE);
  if (!panel) return null;
  const box = [panel, ...panel.children].find(e => /auto|scroll/.test(getComputedStyle(e).overflowY));
  const rows = [...panel.querySelectorAll('[data-find-row], .line')];
  // One number cell per row, in order, whether the numbers sit in their own column or beside each row.
  const textTop = e => { const r = document.createRange(); r.selectNodeContents(e); return r.getClientRects()[0]?.top };
  const level = [...panel.querySelectorAll('.tabular-nums')].flatMap((n, i) => n.textContent && rows[i] ? [Math.abs(textTop(n) - textTop(rows[i]))] : []);
  const range = document.createRange(); range.setStartBefore(rows[0]); range.setEndAfter(rows.at(-1));
  const s = getSelection(); s.removeAllRanges(); s.addRange(range); const text = s.toString(); s.removeAllRanges();
  return {scrollWidth: box.scrollWidth, clientWidth: box.clientWidth, overflow: box.scrollWidth > box.clientWidth, rows: rows.length,
          tallest: Math.max(...rows.map(r => r.getBoundingClientRect().height)), number_drift: Math.round(Math.max(0, ...level)), text}
})()""".replace("VISIBLE", VISIBLE)


def _git(repo, *args):
    subprocess.run(["git", "-c", "user.name=Rig", "-c", "user.email=rig@example.com", *args], cwd=repo, check=True, capture_output=True, timeout=60)


def _measure(leg, root=""):
    leg.wait_for(f"!!{MEASURE.replace('ROOT', root)}", 40, f"a diff in {root or 'the window'}")
    time.sleep(1)
    return leg.eval(MEASURE.replace("ROOT", root))


def _set(leg, on, root=""):
    """Press the visible toggle under *root* until the preference is *on*."""
    toggle = f"{root} {TOGGLE}"
    pressed = f"[...document.querySelectorAll('{toggle}')].find({VISIBLE})?.getAttribute('aria-pressed')"
    if leg.eval(pressed) != str(on).lower():
        leg.click(selector=toggle)
    leg.wait_for(f"{pressed} === '{str(on).lower()}'", 10, "the pressed state")
    # Move the pointer away so no tooltip covers the shot.
    leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=5, y=5)
    time.sleep(0.6)


def _both(leg, name, root, toggle_root=""):
    off = _measure(leg, root)
    copied = off.pop("text")
    leg.record(f"{name}_off", off)
    leg.shot(f"{name}-off")
    if not leg.eval(f"!!document.querySelector('{TOGGLE}')"):
        return True
    _set(leg, True, toggle_root)
    on = _measure(leg, root)
    same = on.pop("text") == copied
    leg.record(f"{name}_on", on)
    leg.record(f"{name}_copy_same", same)
    leg.shot(f"{name}-on")
    _set(leg, False, toggle_root)
    return same


def _open_review(leg, path):
    """Press Review on the finished turn's card, then pick the file."""
    leg.click("Review")
    leg.wait_for(f"!![...document.querySelectorAll('[data-slot=\"review-pane\"]')].find({VISIBLE})", 30, "the Review pane")
    leg.eval(f"""(async () => {{ const r = await import('/src/store/review.ts');
        for (let i = 0; i < 40 && !r.$reviewFiles.get().some(f => f.path.endsWith({json.dumps(path)})); i++) await new Promise(d => setTimeout(d, 250));
        await r.selectReviewFile(r.$reviewFiles.get().find(f => f.path.endsWith({json.dumps(path)}))); return true }})()""")


def _open_preview(leg, path):
    leg.eval(f"""(async () => {{ const lp = await import('/src/lib/local-preview.ts'); const p = await import('/src/store/preview.ts');
        const r = await import('/src/store/review.ts'); r.closeReview();
        p.openPreview(await lp.normalizeOrLocalPreviewTarget({json.dumps(str(path))})); return true }})()""")
    leg.wait_for(f"!!{MEASURE.replace('ROOT', PREVIEW)}", 60, "the preview's Diff view")


PREVIEW = '[data-find-scope="preview"]'
DIALOG = '[data-testid="file-history-dialog"]'


def run(leg):
    config = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "config.yaml"
    text = config.read_text(encoding="utf-8-sig")
    if "\ncheckpoints:" not in text:
        config.write_text(f"{text.rstrip()}\ncheckpoints:\n  enabled: true\n", encoding="utf-8")
    # The run's short system dir: the shots show the folder, and it says nothing about this computer.
    repo = socket_dir(leg.out_dir.parent.name.removeprefix(RUN_PREFIX)) / "garden"
    shutil.rmtree(repo, ignore_errors=True)
    repo.mkdir()
    notes, big = repo / "notes.md", repo / "planting-log.md"
    notes.write_text(BEFORE, encoding="utf-8")
    lines = [f"Entry {n}. " + PROSE * (n % 5) for n in range(1, 6001)]
    big.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "notes.md", "planting-log.md")
    _git(repo, "commit", "-q", "-m", "notes")
    lines = [f"Changed {line}" if n % 3 == 0 else line for n, line in enumerate(lines)]
    lines[4499] = PROSE * 6 + "needle-in-a-wrapped-row " + PROSE * 2
    big.write_text("\n".join(lines) + "\n", encoding="utf-8")

    call = {"name": "patch", "arguments": {"mode": "replace", "path": str(notes), "old_string": OLD, "new_string": NEW}}
    (leg.out_dir.parent / "steps.json").write_text(
        json.dumps({ASK: f"rig-tool-call: {json.dumps(call)} | {ANSWER}"}), encoding="utf-8")
    leg.goto("/")
    leg.eval(f"import('/src/store/session.ts').then(s => {{ s.$currentCwd.set({json.dumps(str(repo))}); return 1 }})")
    _send(leg, ASK)
    leg.wait_for("!!document.querySelector('[data-slot=\"aui_changed-files\"]')", 90, "the finished turn")
    time.sleep(3)
    # A finished turn folds its work away: open the fold, then the edit's own row.
    for closed in ('[data-slot="aui_turn-work-summary"] [aria-expanded="false"]', '[data-tool-row] [aria-expanded="false"]'):
        if not leg.eval(f"!!{MEASURE.replace('ROOT', '')}"):
            leg.click(selector=closed)
            time.sleep(2)
    has_toggle = leg.eval("fetch('/src/store/diff-wrap.ts').then(r => r.text()).then(t => t.includes('diffWrapLines'))")
    leg.record("has_toggle", has_toggle)
    card = _measure(leg)
    card_text = card.pop("text")
    leg.record("card_off", card)
    leg.shot("card-off")
    same = True

    _open_review(leg, "notes.md")
    same &= _both(leg, "review", '[data-slot="review-pane"]')
    if has_toggle:
        # The chat card has no button: it follows the one pressed in Review, live.
        _set(leg, True)
        both = leg.eval("""[...document.querySelectorAll('[data-slot="file-diff-panel"]')].filter(e => !e.closest('[data-slot="review-pane"]'))
            .map(e => [e.scrollWidth, e.clientWidth])""")
        leg.record("card_on_live", both)
        leg.eval("import('/src/store/review.ts').then(r => { r.closeReview(); return 1 })")
        time.sleep(1.5)
        card = _measure(leg)
        same &= card.pop("text") == card_text
        leg.record("card_on", card)
        leg.shot("card-on")
        leg.eval("import('/src/store/diff-wrap.ts').then(r => { r.$diffWrapLines.set(false); return 1 })")

    _open_preview(leg, notes)
    same &= _both(leg, "preview", PREVIEW)

    leg.click(selector='[data-testid="file-history-trigger"]')
    same &= _both(leg, "history", DIALOG, DIALOG)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
    time.sleep(1)
    leg.record("copy_same", same)

    _open_preview(leg, big)
    time.sleep(3)
    scroller = f"""[...document.querySelectorAll('{PREVIEW} [data-slot="file-diff-panel"] > div')].find({VISIBLE})"""
    first = f"""(() => {{ const b = {scroller}, top = b.getBoundingClientRect().top;
        return [...b.querySelectorAll('[data-find-row]')].find(e => e.getBoundingClientRect().bottom > top + 1)?.innerText.slice(0, 20) }})()"""
    first_row = f"""(() => {{ const b = {scroller}, top = b.getBoundingClientRect().top;
        return Number([...b.querySelectorAll('[data-find-row]')].find(e => e.getBoundingClientRect().bottom > top + 1)?.dataset.findRow) }})()"""
    walk = f"""(async () => {{ const b = {scroller}; let worst = 0, rows = 0, last = performance.now();
        for (let i = 0; i <= 60; i++) {{ b.scrollTop = (b.scrollHeight - b.clientHeight) * i / 60;
          await new Promise(r => requestAnimationFrame(() => setTimeout(r))); const now = performance.now();
          worst = Math.max(worst, now - last); last = now; rows = Math.max(rows, b.querySelectorAll('[data-find-row]').length) }}
        for (let i = 0; i < 20; i++) {{ b.scrollTop = b.scrollHeight; await new Promise(r => setTimeout(r, 30)) }}
        const end = [...b.querySelectorAll('[data-find-row]')].at(-2).getBoundingClientRect();
        return {{worst_frame_ms: Math.round(worst), most_rows: rows, last_line_gap: Math.round(b.getBoundingClientRect().bottom - end.bottom)}} }})()"""
    leg.record("big_off", leg.eval(walk))
    if not has_toggle:
        return
    # Near the top the rows' own chunk is mounted from the start; short panes hide what comes after it.
    near = []
    for row in (30, 50, 70, 120):
        _set(leg, False)
        leg.eval(f"({scroller}.scrollTop = {row * 20}, 1)")
        time.sleep(0.6)
        before = leg.eval(first_row)
        _set(leg, True)
        near.append([before, leg.eval(first_row)])
    leg.record("near_top_rows", near)
    leg.record("near_top_held", all(a == b for a, b in near))
    leg.eval(walk)
    leg.eval(f"({scroller}.scrollTop = {scroller}.scrollHeight / 2, 1)")
    time.sleep(0.6)
    before, total = leg.eval(first_row), f"{scroller}.scrollHeight"
    leg.eval(f"({scroller}.closest('[data-slot=\"file-diff-panel\"]').style.width = '260px', 1)")
    time.sleep(1)
    resized, held = leg.eval(total), leg.eval(first_row)
    _set(leg, False)
    _set(leg, True)
    leg.record("resize", {"row_before": before, "row_after": held, "height": resized, "height_reopened": leg.eval(total)})
    # Which chunks are measured differs a little between the two, so their heights only come close.
    leg.record("resize_held", abs(held - before) <= 1 and abs(resized / leg.eval(total) - 1) < 0.05)
    leg.eval(f"({scroller}.closest('[data-slot=\"file-diff-panel\"]').style.width = '', 1)")
    _set(leg, False)
    leg.eval(f"({scroller}.scrollTop = 60000, 1)")
    time.sleep(1)
    leg.record("anchor_off", leg.eval(first))
    leg.eval("""(() => { window.__toggle = 0; document.addEventListener('click', () => { const t = performance.now();
        requestAnimationFrame(() => setTimeout(() => { window.__toggle = Math.round(performance.now() - t) })) }, {capture: true, once: true}) })()""")
    _set(leg, True)
    leg.record("big_toggle_ms", leg.eval("window.__toggle"))
    leg.record("anchor_on", leg.eval(first))
    leg.shot("big-on")
    leg.record("big_on", leg.eval(walk))
    big_state = _measure(leg, PREVIEW)
    big_state.pop("text")
    leg.record("big_on_state", big_state)
    leg.eval(f"({scroller}.scrollTop = 0, 1)")
    leg.eval(f"([...document.querySelectorAll('{PREVIEW}')].find({VISIBLE}).focus(), 1)")
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="f", code="KeyF", windowsVirtualKeyCode=70, modifiers=2)
    time.sleep(1)
    leg.cdp("Input.insertText", text="needle-in-a-wrapped-row")
    time.sleep(2)
    leg.record("find_visible", leg.eval(f"""(() => {{ const mark = document.querySelector('mark[data-find-active]'); if (!mark) return false;
        const box = {scroller}.getBoundingClientRect(), m = mark.getBoundingClientRect();
        return m.top >= box.top && m.bottom <= box.bottom && mark.closest('[data-find-row]').getBoundingClientRect().height > 40 }})()"""))
    leg.shot("find-on")

    leg.eval("(setTimeout(() => location.reload(), 50), 1)")
    time.sleep(4)
    leg.assert_redesign_shell()
    leg.dismiss_first_run()
    _open_review(leg, "notes.md")
    again = _measure(leg, '[data-slot="review-pane"]')
    leg.record("after_reload", not again["overflow"] and again["tallest"] > 40
               and leg.eval(f"[...document.querySelectorAll('{TOGGLE}')].find({VISIBLE}).getAttribute('aria-pressed')") == "true")
    leg.shot("reload-on")
    _set(leg, False)
