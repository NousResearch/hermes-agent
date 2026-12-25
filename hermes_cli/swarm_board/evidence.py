"""Optional evidence policy for a Kanban swarm's review card.

The swarm owner picks how deep verification goes before any review run is
spent: which kinds of earlier work the verifier may reuse, whether it must
run its own independent test for every worker card, and whether it must
re-run the final check itself. Only the selected checks are compiled into the
review card's body, with a cost preview of the extra runs they mean.

The approved policy is a kernel-written ``evidence_policy`` event on the
review card (workers have no tool that writes events, so they cannot relax
it). Its revision is a hash of the rule set. Completing that card requires
completion metadata ``{"evidence": {...}}`` recorded for the CURRENT revision;
anything else is refused before any state changes. Changing the policy
rewrites the card's checks, and a review already approved under the old rules
is reopened together with everything downstream of it.

The kernel checks the evidence the verifier DECLARES (fields present, reuse
within the allowed kinds, one independent test per worker); it cannot observe
whether a command really ran.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from hermes_cli import kanban_db as kb

EVENT_KIND = "evidence_policy"
BLOCKED_EVENT_KIND = "completion_blocked_evidence_policy"

REUSE_KINDS: dict[str, str] = {
    "libraries": "third-party libraries and existing project code",
    "prior_results": "results, caches or reports from earlier runs",
    "worker_evidence": "the workers' own test output and logs",
}

_SECTION_RE = re.compile(r"\n*## Evidence policy \(revision [0-9a-f]+\)\n.*?(?=\n## |\Z)", re.DOTALL)


@dataclass(frozen=True)
class EvidencePolicy:
    """The rule set. ``allow_reuse`` is normalized to a sorted, de-duplicated tuple."""

    allow_reuse: tuple[str, ...] = ()
    independent_tests: bool = False
    fresh_final_check: bool = False

    def __post_init__(self) -> None:
        unknown = sorted(set(self.allow_reuse) - set(REUSE_KINDS))
        if unknown:
            raise ValueError(
                f"unknown reuse kind(s): {', '.join(unknown)} (known: {', '.join(REUSE_KINDS)}, or none)"
            )
        object.__setattr__(self, "allow_reuse", tuple(sorted(set(self.allow_reuse))))

    def as_dict(self) -> dict[str, Any]:
        return {
            "allow_reuse": list(self.allow_reuse),
            "independent_tests": self.independent_tests,
            "fresh_final_check": self.fresh_final_check,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EvidencePolicy:
        return cls(
            allow_reuse=tuple(raw.get("allow_reuse") or ()),
            independent_tests=bool(raw.get("independent_tests")),
            fresh_final_check=bool(raw.get("fresh_final_check")),
        )

    @property
    def revision(self) -> str:
        canonical = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    @property
    def name(self) -> str:
        return next((n for n, p in PRESETS.items() if p == self), "custom")


PRESETS: dict[str, EvidencePolicy] = {
    # A demo may stand on libraries, but the result must be shown working now.
    "demo": EvidencePolicy(allow_reuse=("libraries",), fresh_final_check=True),
    # A strict evaluation reuses nothing and tests every worker independently.
    "strict": EvidencePolicy(independent_tests=True, fresh_final_check=True),
}


def parse_reuse(raw: str) -> tuple[str, ...]:
    """``"none"`` → ``()``; ``"libraries,prior_results"`` → those kinds."""
    kinds = tuple(k.strip() for k in raw.split(",") if k.strip())
    if kinds == ("none",):
        return ()
    EvidencePolicy(allow_reuse=kinds)  # validates
    return kinds


def build_policy(
    preset: Optional[str], *, allow_reuse: Optional[str] = None,
    independent_tests: bool = False, fresh_final_check: bool = False,
) -> Optional[EvidencePolicy]:
    """The policy the CLI flags describe, or None when none was asked for.

    A preset is the starting point; ``allow_reuse`` replaces its reuse list and
    the two switches can only add requirements. Flags without a preset start
    from "everything reusable, nothing extra required".
    """
    if preset is None and allow_reuse is None and not independent_tests and not fresh_final_check:
        return None
    if preset is not None and preset not in PRESETS:
        raise ValueError(f"unknown evidence policy {preset!r} (choose {', '.join(PRESETS)})")
    base = PRESETS[preset] if preset else EvidencePolicy(allow_reuse=tuple(REUSE_KINDS))
    return EvidencePolicy(
        allow_reuse=base.allow_reuse if allow_reuse is None else parse_reuse(allow_reuse),
        independent_tests=base.independent_tests or independent_tests,
        fresh_final_check=base.fresh_final_check or fresh_final_check,
    )


@dataclass(frozen=True)
class Check:
    key: str
    instruction: str
    test_passes: int = 0
    fresh_runs: int = 0


def compile_checks(policy: EvidencePolicy, workers: Sequence[str]) -> list[Check]:
    """Only the checks this policy selects, in the order the verifier does them."""
    allowed = ", ".join(policy.allow_reuse) if policy.allow_reuse else "nothing"
    checks = [Check(
        "reused",
        f"List in `reused` every kind of earlier work your verdict relies on. Allowed: {allowed}. "
        f"Kinds: " + "; ".join(f"`{k}` = {v}" for k, v in REUSE_KINDS.items()) + ".",
    )]
    if policy.independent_tests:
        checks.append(Check(
            "independent_tests",
            "For every worker card (" + ", ".join(workers) + "), run a test you chose or wrote "
            "yourself, not the worker's own test output, and record what ran and its result "
            "under `independent_tests.<card id>`.",
            test_passes=len(workers),
        ))
    if policy.fresh_final_check:
        checks.append(Check(
            "fresh_check",
            "Re-run the final check yourself in this run (never cite earlier output) and record "
            "the command and its result in `fresh_check`.",
            fresh_runs=1,
        ))
    return checks


def _example(policy: EvidencePolicy, workers: Sequence[str]) -> dict[str, Any]:
    evidence: dict[str, Any] = {"policy_revision": policy.revision, "reused": list(policy.allow_reuse[:1])}
    if policy.independent_tests:
        evidence["independent_tests"] = {w: "<what ran> -> <result>" for w in workers}
    if policy.fresh_final_check:
        evidence["fresh_check"] = "<command> -> <result>"
    return {"evidence": evidence}


def render_section(policy: EvidencePolicy, workers: Sequence[str]) -> str:
    """The review-card section: revision, compiled checks, the exact metadata shape."""
    lines = [
        f"## Evidence policy (revision {policy.revision})",
        f"The swarm owner approved the `{policy.name}` evidence policy. Before completing this card:",
    ]
    lines += [f"{i}. {c.instruction}" for i, c in enumerate(compile_checks(policy, workers), start=1)]
    lines += [
        "Complete only with completion metadata shaped like:",
        "`" + json.dumps(_example(policy, workers), ensure_ascii=False) + "`",
        "A completion without it, reusing a kind that is not allowed, or recorded for an older "
        "revision is refused.",
    ]
    return "\n".join(lines)


def cost_preview(policy: EvidencePolicy, workers: Sequence[str]) -> list[str]:
    """Human-readable preview of what the policy makes every review run do."""
    checks = compile_checks(policy, workers)
    tests = sum(c.test_passes for c in checks)
    fresh = sum(c.fresh_runs for c in checks)
    return [
        f"Evidence policy: {policy.name} (revision {policy.revision})",
        "  Reuse allowed: " + (", ".join(policy.allow_reuse) or "none"),
        f"  Checks compiled into the review card: {len(checks)} (" + ", ".join(c.key for c in checks) + ")",
        f"  Cost per review run: {tests} independent test pass{'es' if tests != 1 else ''}, "
        f"{fresh} fresh final run{'s' if fresh != 1 else ''}",
        "  Changing the policy later reopens an approved review, so it is paid again.",
    ]


def evaluate(
    policy: EvidencePolicy, metadata: Optional[dict[str, Any]], workers: Sequence[str],
) -> list[str]:
    """Problems with the declared evidence; ``[]`` means it satisfies the policy."""
    evidence = metadata.get("evidence") if isinstance(metadata, dict) else None
    if not isinstance(evidence, dict):
        return [f"completion metadata needs an `evidence` object for policy revision {policy.revision}"]
    recorded = evidence.get("policy_revision")
    if recorded != policy.revision:
        return [
            f"evidence was recorded for policy revision {recorded or 'none'}, but the approved "
            f"policy is revision {policy.revision}; re-check under the card's current Evidence policy section"
        ]
    problems: list[str] = []
    reused = evidence.get("reused")
    if not isinstance(reused, list) or not all(isinstance(k, str) for k in reused):
        problems.append("`reused` must be a list of reuse kinds (empty when nothing was reused)")
    else:
        for kind in reused:
            if kind not in REUSE_KINDS:
                problems.append(f"unknown reuse kind {kind!r}")
            elif kind not in policy.allow_reuse:
                problems.append(f"reusing {kind} is not allowed by this policy")
    if policy.independent_tests:
        tests = evidence.get("independent_tests")
        tests = tests if isinstance(tests, dict) else {}
        missing = [w for w in workers if not str(tests.get(w) or "").strip()]
        if missing:
            problems.append("independent test missing for: " + ", ".join(missing))
    if policy.fresh_final_check and not str(evidence.get("fresh_check") or "").strip():
        problems.append("`fresh_check` must record the final check you re-ran in this run")
    return problems


class EvidencePolicyError(ValueError):
    """``complete_task`` refused: the declared evidence misses the approved policy.
    A ``ValueError`` so tool error handlers treat it as recoverable."""

    def __init__(self, task_id: str, revision: str, problems: list[str]):
        self.task_id = task_id
        self.revision = revision
        self.problems = list(problems)
        super().__init__(
            f"completion blocked: {task_id} does not meet evidence policy {revision}: " + "; ".join(problems)
        )


def current_policy(conn: sqlite3.Connection, task_id: str) -> Optional[EvidencePolicy]:
    """The approved policy on a card (latest ``evidence_policy`` event), or None."""
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id DESC LIMIT 1",
        (task_id, EVENT_KIND),
    ).fetchone()
    payload = json.loads(row["payload"]) if row and row["payload"] else None
    policy = payload.get("policy") if isinstance(payload, dict) else None
    return EvidencePolicy.from_dict(policy) if isinstance(policy, dict) else None


def gate_completion(conn: sqlite3.Connection, task_id: str, metadata: Optional[dict[str, Any]]) -> None:
    """Refuse a completion whose evidence misses the card's approved policy.

    Runs before ``complete_task``'s write txn: the refusal is audited in its own
    tiny txn and nothing else changes. A human approving the card out of
    ``review`` is exempt, as with the empty-evidence gate.
    """
    row = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row is None or row["status"] == "review":
        return
    policy = current_policy(conn, task_id)
    if policy is None:
        return
    problems = evaluate(policy, metadata, kb.parent_ids(conn, task_id))
    if not problems:
        return
    with kb.write_txn(conn):
        kb._append_event(conn, task_id, BLOCKED_EVENT_KIND, {"revision": policy.revision, "problems": problems})
    raise EvidencePolicyError(task_id, policy.revision, problems)


def with_section(body: str, policy: Optional[EvidencePolicy], workers: Sequence[str]) -> str:
    """``body`` with its Evidence policy section replaced (or dropped for None),
    placed before the swarm protocol block when there is one."""
    body = _SECTION_RE.sub("", body or "")
    if policy is None:
        return body
    section = render_section(policy, workers)
    marker = "\n\n## Swarm protocol"
    if marker in body:
        head, tail = body.split(marker, 1)
        return f"{head}\n\n{section}{marker}{tail}"
    return f"{body}\n\n{section}"


def record_policy(
    conn: sqlite3.Connection, review_id: str, policy: Optional[EvidencePolicy], *,
    approved_by: str, root_id: str,
) -> None:
    """Write the approved policy event on the review card and the swarm root
    (inside the caller's txn)."""
    payload = {
        "policy": policy.as_dict() if policy else None,
        "revision": policy.revision if policy else None,
        "approved_by": approved_by,
        "review_card": review_id,
    }
    kb._append_event(conn, review_id, EVENT_KIND, payload | {"root": root_id})
    kb._append_event(conn, root_id, EVENT_KIND, payload)


@dataclass(frozen=True)
class PolicyChange:
    review_id: str
    old_revision: Optional[str]
    new_revision: Optional[str]
    changed: bool
    reopened: bool = False
    invalidated: list[str] = field(default_factory=list)


def change_policy(
    conn: sqlite3.Connection, root_id: str, review_id: str, policy: Optional[EvidencePolicy], *,
    approved_by: str,
) -> PolicyChange:
    """Approve a new policy (None clears it) for a swarm's review card.

    The card body is recompiled for the new rule set. A review already
    approved (``done``) under the old rules is reopened to ``ready`` and every
    downstream card is re-gated through the shared done-reopen path; a review
    still in flight learns the new revision from its body and a comment, and
    its old-revision evidence is refused at completion.
    """
    terminations: list = []
    with kb.write_txn(conn):
        old = current_policy(conn, review_id)
        if old == policy:
            return PolicyChange(
                review_id, old.revision if old else None, policy.revision if policy else None, changed=False,
            )
        task = kb.get_task(conn, review_id)
        workers = kb.parent_ids(conn, review_id)
        body = with_section((task.body if task else None) or "", policy, workers)
        conn.execute("UPDATE tasks SET body = ? WHERE id = ?", (body, review_id))
        kb._append_event(conn, review_id, "edited", {"fields": ["body"]})
        record_policy(conn, review_id, policy, approved_by=approved_by, root_id=root_id)
        new_rev = policy.revision if policy else "none"
        reopened = bool(conn.execute(
            "UPDATE tasks SET status = 'ready', completed_at = NULL WHERE id = ? AND status = 'done'",
            (review_id,),
        ).rowcount)
        note = f"Evidence policy changed from {old.revision if old else 'none'} to {new_rev} by {approved_by}."
        invalidated: list[str] = []
        if reopened:
            kb._append_event(conn, review_id, "status", {
                "status": "ready", "reason": "evidence_policy_changed", "previous_status": "done",
            })
            note += " The earlier approval no longer counts: review again under the current checks."
            result = kb.invalidate_descendants_for_parent_reopen(conn, review_id, author=approved_by)
            terminations = result["terminations"]
            invalidated = [entry["id"] for entry in result["invalidated"]]
        else:
            note += " Use the Evidence policy section in this card's body."
        kb._insert_comment(conn, review_id, approved_by, note, int(time.time()))
    for pid, claim_lock, started_at in terminations:
        kb._terminate_reclaimed_worker(pid, claim_lock, started_at=started_at)
    kb.recompute_ready(conn)
    return PolicyChange(
        review_id, old.revision if old else None, policy.revision if policy else None,
        changed=True, reopened=reopened, invalidated=invalidated,
    )
