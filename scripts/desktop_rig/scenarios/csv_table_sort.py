"""CSV preview as a typed, sortable table (WORK-026).

Writes two synthetic CSVs into the run dir and opens each in the preview rail the way a
file link does. ``orders.csv`` has identifier zeros (``007``), amounts 2 and 10, a
missing cell and a quoted empty string; the leg clicks the ``amount`` header and records
the order. ``events.csv`` has 1,200 records: without sorting, the leg scrolls the table
itself (keyboard End, then Page Up) and records that rows 501 and 1,200 are reachable,
the status line's range and how many rows are mounted at each stop:

    just desktop-rig shoot scripts/desktop_rig/scenarios/csv_table_sort.py \\
        --expect "main.table=False" --expect "head.table=True" \\
        --expect "head.amount_sorted=2,10,25.5,missing" --expect "head.ids_sorted=010,007,100,001" \\
        --expect "head.row501_reachable=True" --expect "head.row1200_reachable=True" \\
        --expect "head.dom_bounded=True"

``CSV_TABLE_VIDEO=<dir>`` also records the page into ``<dir>/<leg>/``.
"""

import json
import os
import shutil
import time
from pathlib import Path

ORDERS = 'id,customer,amount,note\n007,Ada,10,""\n010,Grace,2,rush\n001,Linus,,\n100,Barbara,25.5,gift\n'


def _events() -> str:
    rows = [f"{n:04d},2026-12-{1 + n % 28:02d},{(n * 37) % 1000}" for n in range(1, 1201)]
    return "event_id,date,value\n" + "\n".join(rows) + "\n"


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
