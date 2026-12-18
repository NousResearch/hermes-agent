"""Revision-bound review for saved ``/plan`` files (``/implement review|comment|approve|...``).

A plan put under review is review-only until the user approves one exact revision of it.
State lives in a sidecar ledger beside the plan (``<plan>.review.json``), so a review spans
sessions and surfaces. A revision is the hash of the plan's text; feedback is pinned to a
section's heading and the hash of that section's text, so a reworded section shows its old
comments as superseded instead of silently carrying them over.

The only thing that records approval is ``approve <revision>`` naming the revision on screen.
Showing the card, closing it, revising, commenting or a changed file never approves, and an
approval stops counting the moment the plan text changes or new feedback lands after it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")


def _sha(text: str, n: int) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def revision_of(text: str) -> str:
    """The revision id shown to the user: a short hash of the plan's exact text."""
    return _sha(text, 12)


@dataclass(frozen=True)
class Section:
    number: int
    title: str
    digest: str


def sections_of(text: str) -> list[Section]:
    """Split a markdown plan on headings; text before the first heading is its own section."""
    chunks: list[tuple[str, list[str]]] = [("(intro)", [])]
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            chunks.append((m.group(1), [line]))
        else:
            chunks[-1][1].append(line)
    if not "\n".join(chunks[0][1]).strip():
        chunks.pop(0)
    return [Section(i, title, _sha("\n".join(body).strip(), 8))
            for i, (title, body) in enumerate(chunks, 1)]


def ledger_path(plan: Path) -> Path:
    return plan.with_name(plan.name + ".review.json")


def load_ledger(plan: Path) -> dict | None:
    """The review ledger for ``plan``, or None when the plan was never put under review."""
    try:
        data = json.loads(ledger_path(plan).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _save(plan: Path, ledger: dict) -> None:
    path = ledger_path(plan)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _new_ledger() -> dict:
    return {"review_only": True, "seq": 0, "feedback": [], "approval": None}


def approval_blocker(ledger: dict | None, text: str) -> str:
    """Why this text may not run (\"\" = it may). Plans never put under review are unaffected."""
    if ledger is None:
        return ""
    approval = ledger.get("approval")
    if not approval:
        return "it is in review and no revision has been approved"
    rev = revision_of(text)
    if approval.get("revision") != rev:
        return (f"the approval was for revision {approval.get('revision')}, "
                f"but the plan is now revision {rev}")
    if approval.get("seq") != ledger.get("seq"):
        return "feedback was added after it was approved"
    return ""


def _open_feedback(ledger: dict, secs: list[Section]) -> tuple[list[dict], list[dict]]:
    current = {(s.title, s.digest) for s in secs}
    open_, superseded = [], []
    for fb in ledger.get("feedback", []):
        (open_ if (fb.get("section"), fb.get("section_hash")) in current else superseded).append(fb)
    return open_, superseded


def render_card(plan_label: str, text: str, ledger: dict | None) -> str:
    """The review card: revision, numbered sections, pinned feedback and approval state."""
    secs = sections_of(text)
    rev = revision_of(text)
    ledger = ledger or _new_ledger()
    lines = [f"Plan review: {plan_label}", f"Revision: {rev}  (review-only: nothing runs until "
             f"you approve this exact revision)", "", "Sections:"]
    open_, superseded = _open_feedback(ledger, secs)
    by_key: dict[tuple, list[dict]] = {}
    for fb in open_:
        by_key.setdefault((fb["section"], fb["section_hash"]), []).append(fb)
    for s in secs:
        lines.append(f"  {s.number}. {s.title}")
        lines.extend(f"       💬 #{fb['id']}: {fb['text']}" for fb in by_key.get((s.title, s.digest), []))
    if superseded:
        lines += ["", "Feedback on sections that have since changed:"]
        lines.extend(f"  #{fb['id']} on \"{fb['section']}\" (rev {fb['revision']}): {fb['text']}"
                     for fb in superseded)
    blocker = approval_blocker(ledger, text)
    lines.append("")
    if not blocker:
        lines.append(f"Approved: revision {rev}. /implement will run exactly this text.")
    else:
        lines.append(f"Not approved: {blocker}.")
        lines.append(f"Approve with: /implement approve {rev}")
    lines.append("Comment: /implement comment <section number> <feedback> · Revise: /implement revise")
    return "\n".join(lines)


def start_review(plan: Path) -> dict:
    ledger = load_ledger(plan)
    if ledger is None:
        ledger = _new_ledger()
        _save(plan, ledger)
    return ledger


def add_feedback(plan: Path, text: str, section_ref: str, comment: str) -> str:
    """Pin ``comment`` to a section (number or heading fragment); any approval stops counting."""
    secs = sections_of(text)
    ref = section_ref.strip().lower()
    match = next((s for s in secs if ref.isdigit() and s.number == int(ref)), None) or next(
        (s for s in secs if ref and ref in s.title.lower()), None)
    if match is None:
        return f"No section {section_ref!r} in this plan; use a number from the review card."
    ledger = start_review(plan)
    ledger["seq"] = int(ledger.get("seq", 0)) + 1
    fb_id = len(ledger["feedback"]) + 1
    ledger["feedback"].append({"id": fb_id, "revision": revision_of(text), "section": match.title,
                               "section_hash": match.digest, "text": comment.strip(),
                               "seq": ledger["seq"]})
    _save(plan, ledger)
    note = " The earlier approval no longer counts." if ledger.get("approval") else ""
    return f"Feedback #{fb_id} pinned to section {match.number} \"{match.title}\".{note}"


def approve(plan: Path, text: str, revision: str) -> str:
    """Approve exactly ``revision``; refuses a revision that is not the plan's current text."""
    rev = revision_of(text)
    revision = revision.strip()
    if not revision:
        return f"Name the revision you reviewed: /implement approve {rev}"
    if revision != rev:
        return (f"Not approved: you named revision {revision}, but the plan is now revision {rev}. "
                "Review the current card first (/implement review).")
    ledger = start_review(plan)
    ledger["approval"] = {"revision": rev, "seq": ledger.get("seq", 0)}
    _save(plan, ledger)
    return f"Approved revision {rev}. /implement runs exactly this text; any edit or new feedback voids it."


def revoke(plan: Path) -> str:
    ledger = load_ledger(plan)
    if not ledger or not ledger.get("approval"):
        return "There is no approval to withdraw."
    ledger["approval"] = None
    _save(plan, ledger)
    return "Approval withdrawn; the plan is review-only again."


def revise_task(plan_path: str, text: str, ledger: dict | None) -> str:
    """The /plan task that revises this file in place from its open feedback."""
    open_, _ = _open_feedback(ledger or _new_ledger(), sections_of(text))
    notes = "\n".join(f"- Section \"{fb['section']}\": {fb['text']}" for fb in open_) or (
        "- (no open feedback: tighten the plan where it is vague)")
    return (f"Revise the existing saved plan in place at `{plan_path}` (use that exact path; do "
            f"not create a new plan file). Address this review feedback:\n{notes}\n"
            "Keep the section headings stable where the content is unchanged. The plan stays in "
            "review: do not implement anything.")
