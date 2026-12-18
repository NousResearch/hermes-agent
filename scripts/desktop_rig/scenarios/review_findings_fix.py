"""Review pane: reviewer findings beside the changed lines, and one explicitly requested fix.

Each leg gets its own scratch git repo with two uncommitted edits. The chat asks for a review and
the rig model answers with a ``review-findings`` block (queued through the fake provider's
one-shot reply file): two findings on changed lines of ``src/cart.ts``, one with no location and
one on a file outside the diff. The scenario checks that nothing was sent when the findings
appeared, opens the SECOND finding (its rows are outlined in the diff), presses "Fix selected
finding", and reads the prompt the agent received back from the leg's ``state.db``: only that
finding, with its location and code. Builds without findings show the plain pane.

A CDP screencast of the whole flow is saved as ``<run>/shots/<leg>-review-findings.mp4``.

    just desktop-rig shoot scripts/desktop_rig/scenarios/review_findings_fix.py --run <id> \\
        --expect "fhead.findings_located=2" --expect "fhead.findings_unlocated=2" \\
        --expect "fhead.fix_requests_on_open=0" --expect "fhead.open_rows=new:3" \\
        --expect "fhead.received_second_only=true"
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import time
from pathlib import Path

# Shared helpers (screencast recorder, git, real mouse presses, stored prompts) from the line-notes
# scenario, loaded by path the way the rig loads scenarios.
_spec = importlib.util.spec_from_file_location("desktop_rig_review_notes", Path(__file__).with_name("review_notes_viewed.py"))
assert _spec is not None and _spec.loader is not None
_notes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_notes)
Recorder, git, press_selector, stored_user_prompts = (
    _notes.Recorder, _notes.git, _notes.press_selector, _notes.stored_user_prompts)

REVIEW = "await import('/src/store/review.ts')"
SESSION = "await import('/src/store/session.ts')"

FILES = {
    "src/cart.ts": "export function total(items) {\n  return items.length\n}\n\nexport const VERSION = 1\n",
    "src/util.ts": "export const id = x => x\n",
}

EDITS = {
    "src/cart.ts": (
        "export function total(items) {\n  let sum = 0\n  for (const item of items) sum += item.price\n"
        "  return sum\n}\n\nexport const VERSION = 2\n"
    ),
    "src/util.ts": "export const id = <T>(x: T) => x\n",
}

FINDINGS = {
    "findings": [
        {"severity": "minor", "title": "Name the accumulator", "path": "src/cart.ts", "line": 2,
         "explanation": "`sum` is fine, but `subtotal` says what it holds."},
        {"severity": "major", "title": "Price can be undefined", "path": "src/cart.ts", "line": 3,
         "explanation": "Items without a price add NaN to the total. Default missing prices to 0."},
        {"severity": "critical", "title": "No test covers total()",
         "explanation": "Add a unit test with an empty cart and an item without a price."},
        {"severity": "info", "title": "Shared helper", "path": "src/other.ts", "line": 9,
         "explanation": "This file is not part of the change."},
    ]
}

REPLY = (
    "I reviewed the uncommitted changes. Four findings:\n\n"
    f"```review-findings\n{json.dumps(FINDINGS, indent=1)}\n```\n"
)

FIX_MARK = "fix this one review finding"


def make_repo(leg) -> Path:
    root = Path(leg.out_dir).parent / f"findings-{leg.name}"
    shutil.rmtree(root, ignore_errors=True)
    repo = root / "work"
    repo.mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    for rel, text in FILES.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "initial")
    git(repo, "checkout", "-q", "-b", "feat/cart")
    for rel, text in EDITS.items():
        (repo / rel).write_text(text, encoding="utf-8")
    return repo


def send_prompt(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    for chunk in (text[i:i + 6] for i in range(0, len(text), 6)):  # typed, so the recording shows it
        leg.cdp("Input.insertText", text=chunk)
        time.sleep(0.03)
    for kind in ("rawKeyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def wait_reply(leg, needle: str) -> None:
    leg.wait_for(f"""[...document.querySelectorAll('[data-role="assistant"]')]
        .some(e => e.innerText.includes({json.dumps(needle)}))""", 90, f"reply with {needle!r}")


def fix_requests(leg) -> int:
    return sum(FIX_MARK in prompt.lower() for prompt in stored_user_prompts(leg))


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    for attempt in range(3):  # the welcome cards can land late on a cold leg
        try:
            leg.dismiss_first_run()
            break
        except RuntimeError:
            if attempt == 2:
                raise
            time.sleep(5)
    repo = make_repo(leg)
    # A re-shoot reuses the leg's state.db: count only this attempt's fix requests.
    baseline = fix_requests(leg)
    rec = Recorder(leg)
    rec.start()

    leg.eval(f"""(async () => {{ const s = {SESSION}; s.setCurrentCwd({json.dumps(str(repo))});
        s.setCurrentCwdExplicit(true); s.setNewChatWorkspaceTarget({json.dumps(str(repo))});
        const r = {REVIEW}; r.closeReview(); r.$reviewScope.set('uncommitted');
        r.revealReview({json.dumps(str(repo))}); return true }})()""")
    leg.wait_for(f"(async () => ({REVIEW}).$reviewFiles.get().length === 2)()", 30, "2 changed files")
    rec.hold(1.0)

    # The rig model's next answer is the reviewer's report (real turn, real gateway, stored).
    reply_file = Path(leg.out_dir).parent / "requests.jsonl.next-reply"
    reply_file.write_text(REPLY, encoding="utf-8")
    send_prompt(leg, "Review my uncommitted changes and report findings.")
    wait_reply(leg, "Four findings")
    rec.hold(2.0)

    has_findings = bool(leg.eval("(async () => { try { await import('/src/store/review-findings.ts'); return true }"
                                 " catch { return false } })()"))
    leg.record("has_findings", str(has_findings).lower())
    if has_findings:
        leg.wait_for("!!document.querySelector('[data-review-findings]')", 20, "findings list")
    rec.hold(1.0)
    leg.record("fix_requests_on_open", fix_requests(leg) - baseline)
    leg.record("findings_located", leg.eval("document.querySelectorAll('[data-review-finding-item=\"located\"]').length"))
    leg.record("findings_unlocated",
               leg.eval("document.querySelectorAll('[data-review-finding-item=\"unlocated\"]').length"))
    leg.shot("findings-listed")

    if not has_findings:
        leg.record("video", rec.stop(Path(leg.out_dir) / f"{leg.name}-review-findings.mp4"))
        return

    # Open the SECOND finding: its file opens, its row is outlined and scrolled to.
    press_selector(leg, '[data-review-finding-item="located"]:nth-of-type(2)')
    leg.wait_for(f"(async () => ({REVIEW}).$reviewSelectedPath.get() === 'src/cart.ts'"
                 f" && !!({REVIEW}).$reviewDiff.get())()", 20, "cart.ts diff")
    leg.wait_for("!!document.querySelector('[data-review-finding=\"open\"]')", 10, "outlined rows")
    rec.hold(1.5)
    leg.record("open_rows", ",".join(leg.eval(
        "[...document.querySelectorAll('[data-review-finding=\"open\"]')].map(e => e.dataset.reviewLine)")))
    leg.record("flagged_rows", ",".join(leg.eval(
        "[...document.querySelectorAll('[data-review-finding]')].map(e => e.dataset.reviewLine)")))
    leg.record("fix_requests_after_opening", fix_requests(leg) - baseline)
    leg.shot("second-finding-open")

    # The one explicit action: fix the selected finding.
    before = leg.eval("document.querySelectorAll('[data-role=\"assistant\"]').length")
    press_selector(leg, "[data-review-finding-fix]")
    leg.wait_for(f"""[...document.querySelectorAll('[data-role="user"]')]
        .some(e => e.innerText.toLowerCase().includes({json.dumps(FIX_MARK)}))""", 30, "fix request in the chat")
    # The pending row ("Waiting for ...") counts as an assistant row; wait for the answer itself.
    leg.wait_for(f"""(() => {{ const rows = document.querySelectorAll('[data-role="assistant"]');
        const text = rows[rows.length - 1]?.innerText.trim() ?? '';
        return rows.length > {before} && !!text && !text.startsWith('Waiting for') }})()""", 90, "model reply")
    rec.hold(2.0)
    prompt = next((p for p in reversed(stored_user_prompts(leg)) if FIX_MARK in p.lower()), "")
    leg.record("received_prompt", prompt)
    leg.record("received_second_only", str(
        "Price can be undefined" in prompt and "src/cart.ts:3" in prompt and "item.price" in prompt
        and "Name the accumulator" not in prompt and "No test covers" not in prompt).lower())
    leg.record("fix_requests_total", fix_requests(leg) - baseline)
    leg.shot("fix-requested")
    leg.record("video", rec.stop(Path(leg.out_dir) / f"{leg.name}-review-findings.mp4"))
