"""CSV preview as a typed, sortable table (WORK-026).

Writes two synthetic CSVs into the run dir and opens each in the preview rail the way a
file link does. ``orders.csv`` has identifier zeros (``007``), amounts 2 and 10, a
missing cell and a quoted empty string; the leg clicks the ``amount`` header and records
the order. ``events.csv`` has 1,200 records: without sorting, the leg scrolls the table
itself (keyboard End, then Page Up) and records that rows 501 and 1,200 are reachable,
the status line's range and how many rows are mounted at each stop. ``big.csv`` has 100,000
records: open time, the last row, and find reaching an unmounted row. ``changes.csv`` has an
uncommitted edit, so it opens on Diff and is switched through Preview, Source and back.
``parts.tsv`` has cells that start with a literal quote and ``spaced.csv`` has blank lines
before the header and between records:

    just desktop-rig shoot scripts/desktop_rig/scenarios/csv_table_sort.py \\
        --expect "main.table=False" --expect "head.table=True" \\
        --expect "head.amount_sorted=2,10,25.5,missing" --expect "head.ids_sorted=010,007,100,001" \\
        --expect "head.row501_reachable=True" --expect "head.row1200_reachable=True" \\
        --expect "head.dom_bounded=True" --expect "head.big_last_row=True" --expect "head.copy_all_exact=True" \\
        --expect "head.big_find=1/1 row 77777" --expect "head.modes=diff,rendered,source,rendered,diff" \\
        --expect 'head.parts_rows=1:"5 inch|2 / 2:"Ada" Lovelace|10 / 3:x\\ty|7' \\
        --expect "head.spaced_rows=1:10|Ada / 2:2|Grace" --expect "head.spaced_header=amount:number,customer:text"

``CSV_TABLE_VIDEO=<dir>`` also records the page into ``<dir>/<leg>/``.
"""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ORDERS = 'id,customer,amount,note\n007,Ada,10,""\n010,Grace,2,rush\n001,Linus,,\n100,Barbara,25.5,gift\n'
PARTS = 'part\tqty\n"5 inch\t2\n"Ada" Lovelace\t10\n"x\ty"\t7\n'
SPACED = "\namount,customer\n10,Ada\n\n2,Grace\n\n"


def _events() -> str:
    rows = [f"{n:04d},2026-12-{1 + n % 28:02d},{(n * 37) % 1000}" for n in range(1, 1201)]
    return "event_id,date,value\n" + "\n".join(rows) + "\n"


def _big() -> str:
    names = ("Ada", "Grace", "Linus", "Barbara", "Edsger")
    rows = [f"{n:06d},{names[n % 5]}{' Needleman' if n == 77_777 else ''},{(n * 7919) % 100_003},2026-12-{1 + n % 28:02d}"
            for n in range(1, 100_001)]
    return "order_id,customer,amount,date\n" + "\n".join(rows) + "\n"


def _changed(folder: Path) -> Path:
    """A committed CSV with one uncommitted edit, so the preview offers Diff."""
    repo = folder / "repo"
    repo.mkdir()
    path = repo / "changes.csv"
    path.write_text(ORDERS, encoding="utf-8")
    git = ["git", "-c", "user.name=rig", "-c", "user.email=rig@example.com", "-c", "commit.gpgsign=false", "-C", str(repo)]
    for args in (["init", "-q"], ["add", "changes.csv"], ["commit", "-qm", "orders"]):
        subprocess.run([*git, *args], check=True, stdin=subprocess.DEVNULL, timeout=30)
    path.write_text(ORDERS.replace("Grace,2,rush", "Grace,3,rush"), encoding="utf-8")
    return path


def open_in_preview(leg, path: Path) -> None:
    leg.eval(f"""(async () => {{
        const lp = await import('/src/lib/local-preview.ts');
        const store = await import('/src/store/preview.ts');
        const target = await lp.normalizeOrLocalPreviewTarget({json.dumps(str(path))});
        if (!target) throw new Error('no preview target');
        store.openPreview(target); return true }})()""")


# Earlier preview tabs keep their tables mounted but hidden: every read targets the
# table the user is looking at.
# Hidden tabs keep their size (visibility/opacity), so width alone does not tell them apart.
ACTIVE_TABLE = ("[...document.querySelectorAll('[data-preview-table]')].find(e => e.getBoundingClientRect().width > 0"
                " && e.checkVisibility({visibilityProperty: true, opacityProperty: true}))")
BOOT_OVERLAY = "[...document.querySelectorAll('[class*=\"z-(--z-onboarding)\"]')].some(e => e.getBoundingClientRect().width > 0)"


def active(leg, expr: str):
    """Evaluate *expr* with ``t`` bound to the visible table (``null`` when none is shown)."""
    return leg.eval(f"(() => {{ const t = {ACTIVE_TABLE} || null; return {expr} }})()")


def column(leg, index: int) -> str:
    return active(leg, f"""t ? [...t.querySelectorAll('tbody tr')]
        .map(r => r.querySelectorAll('td')[{index}]?.innerText.trim()).join(',') : ''""")


def run(leg):
    folder = leg.out_dir.parent / "csv-table" / leg.name
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    orders = folder / "orders.csv"
    orders.write_text(ORDERS, encoding="utf-8")
    events = folder / "events.csv"
    events.write_text(_events(), encoding="utf-8")
    video = os.environ.get("CSV_TABLE_VIDEO")
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg, orders, events)
        _drive_big(leg, folder)
        _drive_modes(leg, _changed(folder))
        _drive_records(leg, folder, "parts", ".tsv", PARTS, "Lovelace")
        _drive_records(leg, folder, "spaced", ".csv", SPACED, "Grace")
    finally:
        if video:
            leg.record("video_frames", str(leg.stop_video()))


def _drive(leg, orders: Path, events: Path) -> None:
    # The boot screen can come back over the shell after the rig's first-run pass.
    # (The provider card shares its layer: click through first-run cards while waiting.)
    deadline = time.monotonic() + 120
    while leg.eval(BOOT_OVERLAY):
        if time.monotonic() > deadline:
            raise TimeoutError(f"[{leg.name}] boot screen / first-run overlay never cleared")
        leg.dismiss_first_run()
        leg.hold(1.0)
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    open_in_preview(leg, orders)
    leg.wait_for("document.body.innerText.includes('Barbara')", 60, "the orders preview")
    leg.hold(2.0)
    has_table = bool(active(leg, "!!(t && t.querySelector('tbody tr'))"))
    leg.record("table", has_table)
    leg.shot("orders")
    if not has_table:
        open_in_preview(leg, events)
        leg.wait_for("document.body.innerText.includes('event_id')", 60, "the events preview")
        leg.hold(2.0)
        leg.shot("events")
        return

    leg.record("ids", column(leg, 0))
    leg.record("cells", active(leg, "t ? [...t.querySelectorAll('[data-cell]')].map(e => e.dataset.cell).join(',') : ''"))
    # Select all belongs to the table, and copies the file's own text.
    active(leg, "(t.querySelector('[data-table-scroller]').focus(), true)")
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="a", code="KeyA", windowsVirtualKeyCode=65, modifiers=2)
    copied = active(leg, """(() => { const clipboardData = new DataTransfer();
        t.querySelector('td').dispatchEvent(new ClipboardEvent('copy', {bubbles: true, cancelable: true, clipboardData}));
        const text = clipboardData.getData('text/plain'); getSelection().removeAllRanges(); return text })()""")
    leg.record("copy_all_exact", copied == ORDERS)
    leg.click(selector='button[aria-label="Sort by amount"]')
    leg.hold(1.5)
    leg.record("amount_sorted", column(leg, 2))
    leg.record("ids_sorted", column(leg, 0))
    leg.shot("orders-sorted")
    leg.click(selector='button[aria-label="Sort by amount"]')
    leg.hold(1.5)
    leg.record("amount_desc", column(leg, 2))
    leg.shot("orders-sorted-desc")

    open_in_preview(leg, events)
    leg.wait_for(f"(() => {{ const t = {ACTIVE_TABLE}; return !!(t && t.querySelector('[data-table-range]')) }})()",
                 60, "the events table")
    leg.hold(2.0)
    leg.record("large_summary", active(leg, "t?.querySelector('[data-table-summary]')?.innerText.trim() ?? ''"))
    leg.record("tables_mounted", leg.eval("document.querySelectorAll('[data-preview-table]').length"))
    mounted = [_stop(leg, "top")]
    leg.shot("events")
    # Unsorted, keyboard only: focus the table's scroller and press End (the last record),
    # then walk back with Page Up until record 501 is on screen.
    active(leg, "(t?.querySelector('[data-table-scroller]')?.focus(), true)")
    _key(leg, "End", 35)
    leg.hold(1.0)
    mounted.append(_stop(leg, "end"))
    leg.record("row1200_reachable", bool(active(leg, f"{IN_VIEW}.includes('1200')")))
    leg.shot("events-end")
    # A screenshot can take focus from the page: put it back on the table before paging.
    active(leg, "(t?.querySelector('[data-table-scroller]')?.focus(), true)")
    leg.record("scroller_focused", bool(active(leg, "document.activeElement === t?.querySelector('[data-table-scroller]')")))
    for _ in range(80):
        if active(leg, f"{IN_VIEW}.includes('501')"):
            break
        _key(leg, "PageUp", 33)
        leg.hold(0.3)
    leg.hold(1.0)
    mounted.append(_stop(leg, "row501"))
    leg.record("row501_reachable", bool(active(leg, f"{IN_VIEW}.includes('501')")))
    leg.record("large_sorted", active(leg, "t ? [...t.querySelectorAll('th[aria-sort]')].some(h => h.getAttribute('aria-sort') !== 'none') : null"))
    leg.record("dom_rows_max", max(mounted))
    leg.record("dom_bounded", max(mounted) < 120)
    leg.shot("events-row501")


# Record ids of rows actually visible under the sticky header (not overscan).
IN_VIEW = ("(() => { const s = t?.querySelector('[data-table-scroller]'); if (!s) return [];"
           " const r = s.getBoundingClientRect(); const head = t.querySelector('thead').getBoundingClientRect().bottom;"
           " return [...t.querySelectorAll('tbody tr[data-row-id]')].filter(e => { const b = e.getBoundingClientRect();"
           " return b.bottom > head + 2 && b.top < r.bottom - 2 }).map(e => e.dataset.rowId) })()")


def _key(leg, key: str, code: int) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=key, windowsVirtualKeyCode=code)


def _stop(leg, name: str) -> int:
    """Record the status line's range and the mounted row count at one scroll stop."""
    leg.record(f"range_{name}", active(leg, "t?.querySelector('[data-table-range]')?.innerText.trim() ?? ''"))
    count = int(active(leg, "t ? t.querySelectorAll('tbody tr[data-row-id]').length : 0") or 0)
    leg.record(f"dom_rows_{name}", count)
    return count


VISIBLE = "e.getBoundingClientRect().width > 0 && e.checkVisibility({visibilityProperty: true, opacityProperty: true})"
# Which body the visible preview shows, read from the content itself rather than the switcher.
SHOWN = f"""(() => {{ const root = [...document.querySelectorAll('[data-find-scope="preview"]')].find(e => {VISIBLE});
    if (!root) return ''; if (root.querySelector('[data-preview-table]')) return 'rendered';
    if (root.querySelector('.preview-source-code')) return 'source';
    return root.querySelector('[data-find-row]') ? 'diff' : 'other' }})()"""


def _drive_big(leg, folder: Path) -> None:
    big = folder / "big.csv"
    big.write_text(_big(), encoding="utf-8")
    leg.record("big_bytes", big.stat().st_size)
    started = time.monotonic()
    open_in_preview(leg, big)
    leg.wait_for(f"{SHOWN} && [...document.querySelectorAll('[data-find-scope=\"preview\"]')]"
                 f".some(e => {VISIBLE} && e.innerText.includes('000001'))", 60, "the 100,000-row preview")
    leg.record("big_open_seconds", round(time.monotonic() - started, 2))
    leg.hold(1.5)
    leg.shot("big")
    if not active(leg, "!!t"):
        return
    leg.record("big_summary", active(leg, "t.querySelector('[data-table-summary]').innerText.trim()"))
    leg.record("big_partial", bool(active(leg, "!!t.querySelector('[data-table-partial]')")))
    active(leg, "(t.querySelector('[data-table-scroller]').focus(), true)")
    # Sixty wheel-sized steps, timed frame to frame in the page.
    leg.record("big_scroll_frame_ms_max", active(leg, """(async () => { const s = t.querySelector('[data-table-scroller]');
        let last = performance.now(), worst = 0;
        for (let i = 0; i < 60; i++) { s.scrollTop += 40000; await new Promise(r => requestAnimationFrame(r));
            const now = performance.now(); worst = Math.max(worst, now - last); last = now } return Math.round(worst) })()"""))
    _key(leg, "End", 35)
    leg.hold(1.0)
    leg.record("big_last_row", bool(active(leg, f"{IN_VIEW}.includes('100000')")))
    _stop(leg, "big_end")
    leg.shot("big-end")
    leg.record("big_sort_ms", active(leg, """(async () => { const from = performance.now();
        t.querySelector('button[aria-label="Sort by amount"]').click();
        await new Promise(r => requestAnimationFrame(() => setTimeout(r))); return Math.round(performance.now() - from) })()"""))
    active(leg, "(t.querySelector('[data-table-scroller]').scrollTop = 0, t.querySelector('[data-table-scroller]').focus(), true)")
    leg.hold(1.0)
    leg.record("big_sorted_first", active(leg, "t.querySelector('tbody tr[data-row-id] td:nth-of-type(3)').innerText.trim()"))
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="f", code="KeyF", windowsVirtualKeyCode=70, modifiers=2)
    leg.hold(1.0)
    leg.cdp("Input.insertText", text="needleman")
    leg.hold(2.0)
    leg.record("big_find", leg.eval(f"""(() => {{ const t = {ACTIVE_TABLE}; const m = t.querySelector('mark[data-find-active]');
        const n = document.querySelector('[role="search"]')?.innerText.match(/\\d+\\s*\\/\\s*\\d+/)?.[0].replace(/\\s/g, '');
        if (!m) return 'no match, bar ' + n;
        const s = t.querySelector('[data-table-scroller]').getBoundingClientRect(), b = m.getBoundingClientRect();
        const seen = b.top >= t.querySelector('thead').getBoundingClientRect().bottom && b.bottom <= s.bottom;
        return n + ' row ' + (seen ? m.closest('tr').dataset.rowId : 'off screen') }})()"""))
    leg.shot("big-find")
    _key(leg, "Escape", 27)


def _drive_modes(leg, path: Path) -> None:
    open_in_preview(leg, path)
    leg.wait_for(f"{SHOWN} === 'diff'", 60, "the changed CSV on Diff")
    leg.hold(1.0)
    seen = [leg.eval(SHOWN)]
    leg.shot("mode-diff")
    for label in ("PREVIEW", "SOURCE", "PREVIEW", "DIFF"):
        # The switcher's own button: the one sharing a row with SOURCE.
        found = leg.eval(f"""(() => {{ document.querySelectorAll('[data-rig-mode]').forEach(e => e.removeAttribute('data-rig-mode'));
            const e = [...document.querySelectorAll('button')].find(e => {VISIBLE} && e.innerText.trim() === {json.dumps(label)}
                && [...e.parentElement.children].some(x => x.innerText.trim() === 'SOURCE'));
            e?.setAttribute('data-rig-mode', ''); return !!e }})()""")
        if not found:
            continue
        leg.click(selector="[data-rig-mode]")
        leg.hold(1.0)
        seen.append(leg.eval(SHOWN))
        if label == "SOURCE":
            leg.shot("mode-source")
    leg.record("modes", ",".join(seen))


def _drive_records(leg, folder: Path, name: str, suffix: str, text: str, marker: str) -> None:
    """Open a small file and record what its table shows: numbered rows and typed headers."""
    path = folder / f"{name}{suffix}"
    path.write_text(text, encoding="utf-8")
    open_in_preview(leg, path)
    # A parse failure shows an alert instead of the rows, so either one ends the wait.
    leg.wait_for(f"[...document.querySelectorAll('[data-find-scope=\"preview\"]')].some(e => {VISIBLE}"
                 f" && (e.innerText.includes({json.dumps(marker)}) || e.querySelector('[role=\"alert\"]')))", 60, path.name)
    leg.hold(1.0)
    leg.shot(name)
    leg.record(f"{name}_rows", active(leg, """t ? [...t.querySelectorAll('tbody tr[data-row-id]')].map(r => r.dataset.rowId + ':'
        + [...r.querySelectorAll('td')].map(c => c.textContent).join('|')).join(' / ') : 'no table'""").replace("\t", "\\t"))
    leg.record(f"{name}_header", active(leg, """t ? [...t.querySelectorAll('th[data-column-kind]')]
        .map(h => h.innerText.trim() + ':' + h.dataset.columnKind).join(',') : 'no table'"""))
