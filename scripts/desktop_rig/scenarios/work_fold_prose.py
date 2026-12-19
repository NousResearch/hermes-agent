"""A settled turn whose report came before its last tool call, read with "Worked for" collapsed.

Seed the chat first (``fold_report_demo``: a user prompt, an assistant report that also calls a tool,
the tool result, then a one-line closer); any stored session of that shape works. The scenario opens
it by route, leaves the fold collapsed, and records whether the report and the closer are on screen
and whether the tool row is folded away:

    just desktop-rig shoot scripts/desktop_rig/scenarios/work_fold_prose.py \\
        --expect "head.report_visible=True" --expect "head.closer_visible=True" \\
        --expect "head.tool_row_visible=False"
"""

import os
import time

CHAT = os.environ.get("RIG_CHAT", "fold_report_demo")
REPORT = "Here is what the dataset holds so far"
CLOSER = "Downloaded and verified"
TOOL_ROW = "ls -la data/"

VISIBLE = """((needle) => [...document.querySelectorAll('[data-slot="aui_response-group"] *')]
  .some(e => e.childElementCount === 0 && (e.textContent || '').includes(needle)
    && e.getClientRects().length > 0 && getComputedStyle(e).visibility !== 'hidden'))"""
SUMMARY = "document.querySelector('[data-slot=\"aui_turn-work-summary\"]')"


def run(leg):
    leg.goto(f"/{CHAT}?profile=default")
    leg.assert_redesign_shell(timeout=120)
    leg.dismiss_first_run()
    leg.wait_for(f"!!{SUMMARY}", 90, "the Worked for line")
    time.sleep(4)  # the boot splash fades out over the already-rendered shell
    leg.record("summary", leg.eval(f"{SUMMARY}.innerText.trim()"))
    leg.record("report_visible", leg.eval(f"{VISIBLE}({REPORT!r})"))
    leg.record("closer_visible", leg.eval(f"{VISIBLE}({CLOSER!r})"))
    leg.record("tool_row_visible", leg.eval(f"{VISIBLE}({TOOL_ROW!r})"))
    leg.shot("work-fold-collapsed")
