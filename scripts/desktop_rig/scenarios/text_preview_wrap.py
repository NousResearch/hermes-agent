"""Word wrap in the file preview: a .txt with long lines, in read and edit view.

Opens a prose .txt, a long .md, and a .ts in the preview rail the way a file link
does, and records whether anything runs off the right edge, whether each line
number sits level with its line, and whether read and edit views lay the text
out at the same height:

    just desktop-rig shoot scripts/desktop_rig/scenarios/text_preview_wrap.py \\
        --expect "main.txt_overflow=True" --expect "head.txt_overflow=False" \\
        --expect "head.ts_overflow=True"
"""

import json
import time
from pathlib import Path

PARAGRAPHS = [
    "Run the weekly garden plan continuously. " + "Water the beds, check the seedlings and write down what changed. " * 4,
    "",
    "Follow the full checklist at ~/garden/checklist.txt. " + "Keep notes short, dated and easy to compare next week. " * 5,
    "",
    "FIRST PRIORITY: " + "Recover the strongest seedlings from last season before planting anything new. " * 3,
    "",
    "https://example.com/" + "a-very-long-unbroken-link-segment-" * 8,
    "",
    "Short last line.",
]
TXT = "\n".join(PARAGRAPHS)
LONG = "\n".join(f"Entry {n}. " + "Long prose that needs to wrap in a narrow pane. " * (n % 7) for n in range(1, 3001)) + "\nneedle at the end"
TS = "export const message = '" + "a long string literal " * 20 + "'\nexport const short = 1\n"

MEASURE = """(() => {
  const body = [...document.querySelectorAll('[data-preview-body]')].find(e => e.checkVisibility({visibilityProperty: true}));
  if (!body) return null;
  const rows = [...body.querySelectorAll('[data-find-row-start]')];
  const drift = rows.map(r => Math.abs(r.getBoundingClientRect().top - r.previousElementSibling.getBoundingClientRect().top));
  return {overflow: body.scrollWidth > body.clientWidth + 1, height: body.scrollHeight, top: body.scrollTop,
          rows: rows.length, drift: Math.max(0, ...drift), text: body.innerText.length};
})()"""


def open_file(leg, path: Path, source=True) -> dict:
    leg.eval(f"""(async () => {{
        const lp = await import('/src/lib/local-preview.ts');
        const store = await import('/src/store/preview.ts');
        store.openPreview(await lp.normalizeOrLocalPreviewTarget({json.dumps(str(path))})); return true }})()""")
    time.sleep(2)
    if source and path.suffix == ".md":
        leg.click("Source")
    leg.wait_for("Boolean([...document.querySelectorAll('[data-preview-body]')].find(e => e.checkVisibility({visibilityProperty: true})))", 60, "source view")
    time.sleep(1.5)
    return leg.eval(MEASURE)


def run(leg):
    folder = leg.out_dir.parent / "text-wrap" / leg.name
    folder.mkdir(parents=True, exist_ok=True)
    files = {"goal.txt": TXT, "journal.md": LONG, "message.ts": TS}
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")

    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()

    txt = open_file(leg, folder / "goal.txt")
    leg.record("txt_overflow", txt["overflow"])
    leg.record("txt_number_drift_px", txt["drift"])
    leg.record("txt_height", txt["height"])
    leg.shot("txt-read")
    # A dragged selection copies the file's own lines: no wrap breaks, no line numbers.
    copied = leg.eval("""(() => { const b = [...document.querySelectorAll('[data-preview-body]')].find(e => e.checkVisibility({visibilityProperty: true}));
        const code = [...b.querySelectorAll('.preview-source-code')]; const r = document.createRange();
        r.setStart(code[0], 0); r.setEnd(code.at(-1), code.at(-1).childNodes.length);
        const s = getSelection(); s.removeAllRanges(); s.addRange(r); const t = s.toString(); s.removeAllRanges(); return t })()""")
    leg.record("txt_copy_exact", copied.strip() == TXT)
    leg.record("txt_copy_text", copied[-200:])

    leg.click("Edit")
    time.sleep(1.5)
    edit = leg.eval("""(() => { const s = [...document.querySelectorAll('.cm-scroller')].find(e => e.checkVisibility({visibilityProperty: true}));
        return {overflow: s.scrollWidth > s.clientWidth + 1,
                height: s.querySelector('.cm-content').getBoundingClientRect().height} })()""")
    leg.record("txt_edit_overflow", edit["overflow"])
    leg.record("txt_edit_height", edit["height"])
    leg.shot("txt-edit")
    leg.click("Cancel")

    journal = open_file(leg, folder / "journal.md")
    leg.record("md_overflow", journal["overflow"])
    leg.record("md_rows_mounted", journal["rows"])
    # Find jumps to a line far outside the mounted rows and paints it on screen.
    leg.eval("""([...document.querySelectorAll('[data-find-scope="preview"] [data-preview-body]')]
        .find(e => e.checkVisibility({visibilityProperty: true})).focus(), 1)""")
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="f", code="KeyF", windowsVirtualKeyCode=70, modifiers=2)
    time.sleep(1)
    leg.cdp("Input.insertText", text="Entry 1777.")
    time.sleep(2)
    leg.record("md_find_visible", leg.eval("""(() => {
        const mark = document.querySelector('mark[data-find-active]'); if (!mark) return false;
        const box = mark.closest('[data-preview-body]').getBoundingClientRect(), m = mark.getBoundingClientRect();
        return m.top >= box.top && m.bottom <= box.bottom })()"""))
    leg.shot("md-find")
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
    # Reach the last line of a 3,001-line file through the real scroller.
    end = leg.eval("""(async () => { const b = [...document.querySelectorAll('[data-preview-body]')].find(e => e.checkVisibility({visibilityProperty: true}));
        for (let i = 0; i < 40; i++) { b.scrollTop = b.scrollHeight; await new Promise(r => setTimeout(r, 50)) }
        const box = b.getBoundingClientRect();
        const last = [...b.querySelectorAll('[data-find-row-start] pre')].at(-1).getBoundingClientRect();
        return {text: b.innerText.includes('needle at the end'), gap: Math.round(box.bottom - last.bottom)} })()""")
    leg.record("md_end_reached", end["text"])
    leg.record("md_end_gap_px", end["gap"])
    leg.shot("md-end")

    ts = open_file(leg, folder / "message.ts")
    leg.record("ts_overflow", ts["overflow"])
    leg.shot("ts-read")

    # Edit view, scrolled right: the code must not show through the line numbers.
    leg.click("Edit")
    time.sleep(1.5)
    gutter = """(() => { const s = [...document.querySelectorAll('.cm-scroller')].find(e => e.checkVisibility({visibilityProperty: true}));
        s.scrollLeft = 120; const g = s.querySelector('.cm-gutters');
        const c = document.createElement('canvas').getContext('2d'); c.fillStyle = getComputedStyle(g).backgroundColor; c.fillRect(0, 0, 1, 1);
        return {scrolled: s.scrollLeft, alpha: c.getImageData(0, 0, 1, 1).data[3]} })()"""
    state = leg.eval(gutter)
    leg.record("ts_edit_scrolled_px", state["scrolled"])
    leg.record("ts_edit_gutter_alpha", state["alpha"])
    time.sleep(0.5)
    leg.shot("ts-edit-scrolled")
    leg.cdp("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "dark"}])
    time.sleep(1.5)
    leg.shot("ts-edit-scrolled-dark")
    leg.cdp("Emulation.setEmulatedMedia", features=[])
    leg.eval("(document.documentElement.setAttribute('data-hermes-glass', ''), 1)")
    leg.record("ts_edit_gutter_alpha_glass", leg.eval(gutter)["alpha"])
    leg.eval("(document.documentElement.removeAttribute('data-hermes-glass'), 1)")
    leg.click("Cancel")
