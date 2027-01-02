"""Approving a guarded file write shows what will change, for an edit, a new file and a patch.

The fake model asks to edit ``AGENTS.md``, create ``CLAUDE.md`` and patch ``AGENTS.md`` in V4A form; each
card is shot and answered (deny, allow, allow), a long rewrite is shot in dark mode and denied, and the file is read back after the answer:

    just desktop-rig up --leg fdbase=origin/main --leg fdhead=.
    just desktop-rig shoot --run <run> scripts/desktop_rig/scenarios/approval_file_diff.py \\
        --expect "fdhead.edit_shows_change=True" --expect "fdhead.new_shows_change=True" \\
        --expect "fdhead.v4a_shows_change=True" --expect "fdhead.files_match_answers=True" \\
        --expect "fdbase.edit_shows_change=False"
"""

import json
import time

from scripts.desktop_rig.scenarios.approval_why_line import DENY, _send

CARD = '[data-slot="tool-approval-card"]'
BEFORE = "# Project rules\n\n- Run the tests before every commit.\n- Use tabs for indentation.\n- Keep functions short.\n"
OLD, NEW = "- Use tabs for indentation.", "- Use four spaces for indentation."
FRESH = "# Claude notes\n\n- Read AGENTS.md first.\n"


def _ask(leg, label, words, name, arguments, *shown):
    _send(leg, f"r{int(time.time())} {words}\nrig-tool-call: {json.dumps({'name': name, 'arguments': arguments})}")
    leg.wait_for(f"!!document.querySelector('{DENY}')", 90, f"the {label} card")
    time.sleep(1.5)
    text = leg.eval(f"document.querySelector('{CARD}')?.innerText ?? ''")
    leg.record(f"{label}_card", text)
    leg.record(f"{label}_shows_change", all(part in text for part in shown))
    leg.shot(label)


def _answer(leg, selector):
    leg.eval(f"document.querySelector('{selector}').click()")
    leg.wait_for(f"!document.querySelector('{CARD}')", 30, "the card to close")
    time.sleep(3)


def run(leg):
    repo = leg.out_dir.parent / "legs" / leg.name / "website"
    repo.mkdir(exist_ok=True)
    agents, claude = repo / "AGENTS.md", repo / "CLAUDE.md"
    agents.write_text(BEFORE, encoding="utf-8")
    claude.unlink(missing_ok=True)
    edited = BEFORE.replace(OLD, NEW)
    _ask(leg, "edit", "switch the project to four spaces", "patch",
         {"mode": "replace", "path": str(agents), "old_string": OLD, "new_string": NEW}, OLD[2:], NEW[2:])
    _answer(leg, DENY)
    ok = agents.read_text(encoding="utf-8-sig") == BEFORE
    _ask(leg, "new", "add notes for Claude", "write_file", {"path": str(claude), "content": FRESH}, "Read AGENTS.md first.")
    _answer(leg, "[data-approval-run]")
    ok = ok and claude.exists() and claude.read_text(encoding="utf-8-sig") == FRESH
    patch = f"*** Begin Patch\n*** Update File: {agents}\n@@\n-{OLD}\n+{NEW}\n*** End Patch"
    _ask(leg, "v4a", "try the four spaces change again", "patch", {"mode": "patch", "patch": patch}, OLD[2:], NEW[2:])
    _answer(leg, "[data-approval-run]")
    ok = ok and agents.read_text(encoding="utf-8-sig") == edited
    # A rewrite taller than the card, with a line wider than it, in dark mode: it scrolls and wraps.
    leg.cdp("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "dark"}])
    wide = "- " + "Explain every decision in plain words before you change anything. " * 6
    rules = "".join(f"- Rule {n}: keep module {n} small and tested.\n" for n in range(1, 31))
    _ask(leg, "long", "rewrite the rules", "write_file",
         {"path": str(agents), "content": f"# Project rules\n\n{wide}\n{rules}"}, "Rule 1:", "Rule 30:")
    leg.record("long_fits", leg.eval(f"""(() => {{ const d = document.querySelector('{CARD} [data-slot="file-diff-panel"]')
        return !!d && d.scrollHeight > d.clientHeight && d.scrollWidth <= d.clientWidth }})()"""))
    _answer(leg, DENY)
    leg.record("files_match_answers", ok and agents.read_text(encoding="utf-8-sig") == edited)
