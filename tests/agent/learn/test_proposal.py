"""Invariants for proposal-only learned-lesson staging (agent/learn/proposal.py)."""

from __future__ import annotations

import threading

import pytest

from agent.learn.proposal import Current, LessonKind, ProposalError, ProposalScope, ProposalStore, parse_lessons

SCOPE = ProposalScope(session_id="s1", profile="default", project="/repo")


class Targets:
    """Trusted resolver stand-in: only known (kind, destination) keys resolve; others refuse."""

    def __init__(self, files: dict[tuple[str, str], str | None]) -> None:
        self.files = dict(files)
        self.reads: list[tuple[str, str]] = []

    def read(self, kind: LessonKind, destination: str) -> Current:
        self.reads.append((kind.value, destination))
        key = (kind.value, destination)
        if key not in self.files:
            raise PermissionError(destination)
        text = self.files[key]
        return Current(text, f"/repo/{kind.value}/{destination}", repr(text))


def lesson(kind="rule", destination="AGENTS.md", before="old\n", after="new\n", **extra):
    item = {"kind": kind, "destination": destination, "evidence": "user said so", "reason": "repo convention",
            "before": before, "after": after}
    item.update(extra)
    return item


def two_file_payload(rule_after="rule v1\n"):
    return {"lessons": [
        lesson(after=rule_after),
        lesson(kind="skill", destination="setup-env", before="", after="---\nname: setup-env\n---\n"),
        lesson(kind="skip", destination="", before="", after=""),
    ]}


def make_targets():
    return Targets({("rule", "AGENTS.md"): "old\n", ("skill", "setup-env"): None})


def test_multi_file_approval_applies_only_current_version_after_revision():
    targets, applied = make_targets(), []
    store = ProposalStore()
    v1 = store.stage(SCOPE, two_file_payload(), targets.read)
    assert v1.diffs[0] == "--- a/rule:AGENTS.md\n+++ b/rule:AGENTS.md\n@@ -1 +1 @@\n-old\n+rule v1\n"
    assert v1.diffs[1].startswith("--- /dev/null\n+++ b/skill:setup-env\n")
    assert [c.kind for c in v1.changes] == [LessonKind.RULE, LessonKind.SKILL]

    # A revision with IDENTICAL content still invalidates the reviewed version + digest.
    v2 = store.stage(SCOPE, two_file_payload(), targets.read)
    assert (v2.version, v2.digest) != (v1.version, v1.digest)
    with pytest.raises(ProposalError, match="stale"):
        store.approve(SCOPE, v1.version, v1.digest, targets.read, applied.append)
    with pytest.raises(ProposalError, match="digest"):
        store.approve(SCOPE, v2.version, v1.digest, targets.read, applied.append)
    assert applied == []

    result = store.approve(SCOPE, v2.version, v2.digest, targets.read, applied.append)
    assert applied == [result] and isinstance(result, tuple) and len(result) == 2
    with pytest.raises(ProposalError, match="no pending"):  # one-shot
        store.approve(SCOPE, v2.version, v2.digest, targets.read, applied.append)


def test_changed_target_blocks_every_write_and_other_scopes_cannot_approve():
    targets, applied = make_targets(), []
    store = ProposalStore()
    view = store.stage(SCOPE, two_file_payload(), targets.read)
    other = ProposalScope(session_id="s1", profile="work", project="/repo")
    with pytest.raises(ProposalError, match="no pending"):
        store.approve(other, view.version, view.digest, targets.read, applied.append)

    targets.files[("skill", "setup-env")] = "someone created it\n"  # second target drifted
    with pytest.raises(ProposalError, match="changed"):
        store.approve(SCOPE, view.version, view.digest, targets.read, applied.append)
    assert applied == []


@pytest.mark.parametrize("payload, match", [
    ({"lessons": [lesson(before="stale\n")]}, "exact current text"),
    ({"lessons": [lesson(destination="../../etc/passwd")]}, "refused"),
    ({"lessons": [lesson(kind="tool")]}, "unknown kind"),
    ({"lessons": [lesson(extra_path="/x")]}, "exactly the fields"),
    ({"lessons": [lesson(), lesson(after="other\n")]}, "only once"),
    ({"lessons": [lesson(after="\ud800")]}, "UTF-8"),
])
def test_staging_fails_closed_and_kills_previous_proposal(payload, match):
    targets = make_targets()
    store = ProposalStore()
    store.stage(SCOPE, two_file_payload(), targets.read)
    with pytest.raises(ProposalError, match=match):
        store.stage(SCOPE, payload, targets.read)
    assert store.pending(SCOPE) is None


def test_revision_cannot_race_between_verification_and_apply():
    targets, store = make_targets(), ProposalStore()
    view = store.stage(SCOPE, two_file_payload(), targets.read)
    in_apply, release, revised = threading.Event(), threading.Event(), threading.Event()

    def slow_apply(changes):
        in_apply.set()
        assert release.wait(5)

    approver = threading.Thread(target=store.approve, args=(SCOPE, view.version, view.digest, targets.read, slow_apply))
    approver.start()
    assert in_apply.wait(5)
    reviser = threading.Thread(target=lambda: (store.stage(SCOPE, two_file_payload("rule v2\n"), targets.read), revised.set()))
    reviser.start()
    assert not revised.wait(2)  # the revision blocks until the approved apply finishes
    release.set()
    approver.join(5)
    reviser.join(5)
    assert revised.is_set() and store.pending(SCOPE).lessons[0].after == "rule v2\n"


def test_parse_rejects_non_object_payloads():
    with pytest.raises(ProposalError):
        parse_lessons([lesson()])
    with pytest.raises(ProposalError):
        parse_lessons({"lessons": [lesson()], "apply": True})
