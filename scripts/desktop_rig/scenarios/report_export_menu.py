"""Export menu on a rendered Markdown report (WORK-012).

Writes a cited report (a table, a repeated citation, a link inside italics and an
evidence quote) into the run dir, opens it in the preview rail the way a file link
does, then, where the leg has the menu, opens it, exports every available format and
reopens the exported PDF in the preview. Records whether the leg has the menu, which
formats it offered, and what the export wrote:

    just desktop-rig shoot scripts/desktop_rig/scenarios/report_export_menu.py \\
        --expect "main.export_button=False" --expect "head.export_button=True"

``REPORT_EXPORT_TAKE`` names the take (its own report folder, so takes never share
files); ``REPORT_EXPORT_VIDEO=<dir>`` also records the page into ``<dir>/<leg>/``
(see ``Leg.stop_video`` for turning the frames into an MP4).
"""

import json
import os
import shutil
import time
from pathlib import Path

REPORT = """# Q3 support automation review

Ticket handling time fell 32% during the six-week pilot.[1] The same pilot
reported higher first-contact resolution.[1][2] *See the
[rollout plan](https://example.org/rollout) before quoting these figures.*

| Metric | Value | Source |
| --- | --- | --- |
| Handling time | -32% | [1] |
| First-contact resolution | +9 pts | [2] |

Production rollout has **not** started.

## Sources

[1] https://example.com/pilot-results — Pilot results
    > "Median handling time fell from 9.4 to 6.4 minutes."
[2] https://example.net/fcr-study — FCR study
"""

TRIGGER = '[data-testid="report-export-trigger"]'
MENU = '[data-testid="report-export-menu"]'


def open_in_preview(leg, path: Path) -> None:
    leg.eval(f"""(async () => {{
        const lp = await import('/src/lib/local-preview.ts');
        const store = await import('/src/store/preview.ts');
        const target = await lp.normalizeOrLocalPreviewTarget({json.dumps(str(path))});
        if (!target) throw new Error('no preview target');
        store.openPreview(target); return true }})()""")


def run(leg):
    take = os.environ.get("REPORT_EXPORT_TAKE", "take")
    folder = leg.out_dir.parent / "report-export" / leg.name / take
    if folder.exists():  # a re-shoot never reads files an earlier attempt wrote
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    report = folder / "q3-support-review.md"
    report.write_text(REPORT, encoding="utf-8")
    video = os.environ.get("REPORT_EXPORT_VIDEO")
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg, report)
    finally:
        if video:
            leg.record("video_frames", str(leg.stop_video()))


def clear_notifications(leg) -> None:
    """Drop toasts an earlier shoot left in this app, so every shot shows only this take's."""
    leg.eval("""(async () => {
        const n = await import('/src/store/notifications.ts');
        n.clearNotifications(); return true })()""")


def toast_text(leg) -> str:
    return leg.eval("""(async () => {
        const n = await import('/src/store/notifications.ts');
        return n.$notifications.get().map(x => [x.title, x.message].join(': ')).join(' | ') })()""")


def _drive(leg, report: Path) -> None:
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    clear_notifications(leg)
    open_in_preview(leg, report)
    leg.wait_for("""[...document.querySelectorAll('[data-preview-markdown]')]
        .some(m => m.innerText.includes('Q3 support automation review'))""", 60, "the rendered report")
    leg.hold(2.0)
    has_menu = bool(leg.eval(f"""[...document.querySelectorAll({json.dumps(TRIGGER)})]
        .some(e => e.getBoundingClientRect().width > 0)"""))
    leg.record("export_button", has_menu)
    leg.shot("preview")
    if not has_menu:
        return

    leg.click(selector=TRIGGER)
    leg.wait_for(f"""(() => {{ const m = document.querySelector({json.dumps(MENU)});
        return !!m && !/Checking/.test(m.innerText) }})()""", 60, "the export menu's preflight")
    leg.hold(1.5)
    offered = leg.eval(f"""[...document.querySelectorAll('{MENU} [data-format]')]
        .map(e => e.dataset.format + (e.getAttribute('aria-disabled') === 'true' ? '-' : '+')).join(',')""")
    leg.record("formats", offered)
    leg.shot("menu")

    leg.click(selector='[data-testid="report-export-run"]')
    leg.wait_text("Report exported", 180)
    leg.hold(2.5)
    leg.shot("exported")
    leg.record("toast", toast_text(leg))
    out = report.parent / f"{report.stem}-export"
    leg.record("written", ",".join(sorted(p.suffix.lstrip(".") for p in out.glob(f"{report.stem}.*"))))

    if leg.eval("[...document.querySelectorAll('button')].some(b => b.innerText.trim() === 'Open PDF')"):
        leg.click("Open PDF")
        leg.wait_for("""!![...document.querySelectorAll('iframe,embed,object')]
            .find(e => /pdf|blob:/i.test(e.getAttribute('src') || e.getAttribute('data') || ''))""", 60, "the PDF preview")
        leg.hold(3.0)
        leg.shot("reopened")
        leg.record("reopened_pdf", True)

    # Markdown is verified byte-for-byte, so only Word and PDF have link_targets.
    check = out / f"{report.stem}.export.json"
    manifest = json.loads(check.read_text(encoding="utf-8-sig"))
    outputs = manifest["outputs"]
    leg.record("verified", ",".join(f"{k}={v.get('verified')}" for k, v in outputs.items()))
    open_in_preview(leg, check)
    marker = "link_targets" if {"docx", "pdf"}.intersection(outputs) else "snapshot_sha256"
    leg.wait_for(f"document.body.innerText.includes({json.dumps(marker)})", 60, "the export check")
    leg.hold(3.0)
    leg.shot("verified")
    time.sleep(0.2)
