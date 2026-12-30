"""Does a file link that names a line open the preview there, with the line highlighted?

The agent's reply links a long file at a line and at a range, a Markdown and an HTML file at a line, and
the plain Markdown file. The scenario clicks the links in the reply with the mouse and reads which line
numbers are on screen and which are highlighted. ``RIG_MACHINE=<label>`` runs the chat on that machine:

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/preview_opens_at_line.py \\
        --expect "main.line_selected=[]" --expect "head.line_selected=[1850]" \\
        --expect "head.range_selected=[2400, 2420]" --expect "head.again_visible=True"
"""

import json
import os
import time

PY = "\n".join(
    f"def order_{n // 5}(items):" if n % 5 == 1 else f"    total_{n} = sum(item.price for item in items)  # line {n}"
    for n in range(1, 3001)
)
# Wrapping paragraphs, so rows differ in height and a jump cannot be computed from the line number alone.
MD = "\n".join(
    f"## Step {n}" if n % 10 == 1 else f"Line {n}. " + "Check the order against the ledger before you move on. " * (n % 6)
    for n in range(1, 1501)
)
HTML = "<!doctype html>\n<h1>Report</h1>\n" + "\n".join(f"<p>Paragraph on line {n}</p>" for n in range(3, 901))

READ = """(() => {
  const body = [...document.querySelectorAll('[data-preview-body]')].find(e => e.checkVisibility({visibilityProperty: true}));
  if (!body) return null;
  const box = body.getBoundingClientRect();
  const cells = [...body.querySelectorAll('.tabular-nums')].map(e => ({n: +e.innerText, r: e.getBoundingClientRect(), on: e.className.includes('bg-amber-200/45')}));
  const seen = cells.filter(c => c.r.top >= box.top - 1 && c.r.bottom <= box.bottom + 1);
  const on = cells.filter(c => c.on);
  return {first: seen[0]?.n ?? null, last: seen.at(-1)?.n ?? null, selected: on.map(c => c.n),
          place: on.length ? Math.round(100 * (on[0].r.top - box.top) / box.height) : null, top: body.scrollTop, height: body.scrollHeight};
})()"""


def click_link(leg, name):
    """Press the preview button on the reply's card for ``name`` with the mouse."""
    find = f"""[...document.querySelectorAll('span[title]')].filter(e => e.title.endsWith({json.dumps("/" + name)})).at(-1)?.parentElement.querySelector('button:last-of-type')"""
    leg.eval(f"({find}.scrollIntoView({{block: 'center'}}), 1)")
    time.sleep(0.6)
    label, x, y = leg.eval(f"(() => {{ const b = {find}, r = b.getBoundingClientRect(); return [b.innerText.trim(), r.x + r.width / 2, r.y + r.height / 2] }})()")
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)
    time.sleep(2.5)
    return label


def wheel(leg, dy):
    point = leg.eval("""(() => { const r = [...document.querySelectorAll('[data-preview-body]')]
        .find(e => e.checkVisibility({visibilityProperty: true}))?.getBoundingClientRect(); return r ? [r.x + r.width / 2, r.y + r.height / 2] : null })()""")
    if not point:  # Before this change a second click on the same link closed the preview.
        return
    x, y = point
    leg.cdp("Input.dispatchMouseEvent", type="mouseWheel", x=x, y=y, deltaX=0, deltaY=dy)
    time.sleep(1)


def rewrite(leg, path, text):
    """Change the open file on disk; true once the preview has replaced its text with the new one."""
    visible = "[...document.querySelectorAll('[data-preview-body]')].find(e => e.checkVisibility({visibilityProperty: true}))"
    leg.eval(f"({visible}.beforeRewrite = true, 1)")
    path.write_text(text, encoding="utf-8")
    for _ in range(40):
        time.sleep(0.5)
        if leg.eval(f"(() => {{ const b = {visible}; return Boolean(b && !b.beforeRewrite) }})()"):
            time.sleep(1.5)
            return True
    return False


def run(leg):
    machine = os.environ.get("RIG_MACHINE")
    folder = leg.out_dir.parent / "line-links" / leg.name / f"r{int(time.time())}"
    folder.mkdir(parents=True)
    for name, text in {"orders.py": PY, "guide.md": MD, "report.html": HTML}.items():
        (folder / name).write_text(text, encoding="utf-8")

    links = ["orders.py:1850", "orders.py#L2400-L2420", "guide.md:940", "guide.md", "report.html#L600", "orders.py:99999"]
    prompt = f"Where are order totals computed? ({folder.name})"
    reply = "The totals are added up here, and the guide explains why:\n\n" + "\n\n".join(f"[{n}]({folder}/{n})" for n in links)
    reply += f"\n\n[the last order](file://{folder}/orders.py#L700)"
    (leg.out_dir.parent / "steps.json").write_text(json.dumps({prompt: reply}), encoding="utf-8")

    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()
    leg.switch_machine(machine)  # None is this computer; the app remembers the last run's machine.
    leg.click(selector='[data-slot="composer-rich-input"]')
    leg.cdp("Input.insertText", text=prompt)
    time.sleep(0.5)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)
    leg.wait_for(f"document.querySelectorAll('span[title^={json.dumps(str(folder))}]').length >= {len(links)}", 90, "the reply's links")
    time.sleep(4)

    def record(key, shot=None):
        state = leg.eval(READ) or {}
        chosen = state.get("selected") or []
        leg.record(f"{key}_selected", chosen if len(chosen) < 2 else [chosen[0], chosen[-1]])
        leg.record(f"{key}_on_screen", [state.get("first"), state.get("last")])
        leg.record(f"{key}_place_pct", state.get("place"))
        if shot:
            leg.shot(shot)
        return state

    click_link(leg, "orders.py:1850")
    record("line", "line")
    wheel(leg, -9000)
    record("scrolled_away")
    leg.record("again_button", click_link(leg, "orders.py:1850"))
    again = record("again")
    leg.record("again_visible", bool(again) and (again["first"] or 0) <= 1850 <= (again["last"] or 0))

    # The agent rewrites the file: a reader still on the line stays, one who scrolled away is not pulled back.
    if not machine:
        if not again:
            click_link(leg, "orders.py:1850")
        leg.record("reload_unmoved_seen", rewrite(leg, folder / "orders.py", PY + "\n# one more line"))
        record("reload_unmoved")
        wheel(leg, -9000)
        leg.record("reload_moved_seen", rewrite(leg, folder / "orders.py", PY + "\n# one more line\n# and another"))
        record("reload_moved")

    click_link(leg, "orders.py#L2400-L2420")
    record("range", "range")
    leg.cdp("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "dark"}])
    time.sleep(1.5)
    leg.shot("range-dark")
    leg.cdp("Emulation.setEmulatedMedia", features=[])
    time.sleep(1)
    click_link(leg, "orders.py#L700")
    record("file_url")
    click_link(leg, "orders.py:99999")
    record("past_end")
    click_link(leg, "guide.md:940")
    record("markdown", "markdown")
    click_link(leg, "guide.md")
    leg.record("plain_markdown_rendered", leg.eval("Boolean([...document.querySelectorAll('[data-preview-markdown] h2')].find(e => e.checkVisibility({visibilityProperty: true})))"))
    click_link(leg, "report.html#L600")
    record("html")

    # An open editor keeps its unsaved text and moves to the line.
    click_link(leg, "orders.py:1850")
    leg.click("Edit")
    time.sleep(1.5)
    leg.cdp("Input.insertText", text="UNSAVED ")
    time.sleep(0.5)
    click_link(leg, "orders.py#L2400-L2420")
    leg.record("editor", leg.eval("""(() => { const s = [...document.querySelectorAll('.cm-scroller')].find(e => e.checkVisibility({visibilityProperty: true}));
        if (!s) return null; const b = s.getBoundingClientRect();
        const seen = [...s.querySelectorAll('.cm-lineNumbers .cm-gutterElement')].filter(e => { const r = e.getBoundingClientRect(); return r.height && r.top >= b.top && r.bottom <= b.bottom }).map(e => +e.innerText);
        return [seen[0], seen.at(-1)] })()"""))
    leg.record("draft_kept", leg.eval("""(async () => { const p = await import('/src/store/preview-edit.ts'), t = await import('/src/store/preview.ts');
        return t.$previewTabs.get().some(tab => (p.previewDraft(tab.id)?.draft ?? '').includes('UNSAVED ')) })()"""))
    leg.record("line_in_storage", leg.eval("""/"line":/.test(localStorage.getItem('hermes.desktop.previewTabs.v2') ?? '')"""))
    leg.click("Cancel")
