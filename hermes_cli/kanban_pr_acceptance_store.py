"""Persist acceptance with the same ownership snapshot as the terminal write."""
from __future__ import annotations

import subprocess

from hermes_cli.kanban_db_connect import write_txn
from hermes_cli.kanban_pr_acceptance import _PR, _collect_acceptance


def _snapshot(conn, task_id):
    row = conn.execute("SELECT current_run_id, status, completion_contract FROM tasks WHERE id=?", (task_id,)).fetchone()
    return tuple(row) if row else None


def prepare_acceptance(conn, task_id, expected_run_id, metadata):
    snapshot = _snapshot(conn, task_id)
    if snapshot is None:
        return False
    run_id, status, contract = snapshot
    if not contract or contract == "local-only":
        return None
    if status not in {"running", "ready", "blocked", "review"} or (expected_run_id is not None and run_id != expected_run_id):
        return False
    published_pr = metadata.get("published_pr") if isinstance(metadata, dict) else None
    match = _PR.fullmatch(published_pr) if isinstance(published_pr, str) else None
    # Publication binds once. Retrying cannot replace the task's PR with a green sibling.
    if match and contract == match[1]:
        with write_txn(conn):
            if _snapshot(conn, task_id) != snapshot:
                return False
            conn.execute("UPDATE tasks SET completion_contract=? WHERE id=?", (published_pr, task_id))
        snapshot = (run_id, status, published_pr)
        contract = published_pr
    # The assignee profile's gh login owns the repo: acceptance must not run as
    # the ambient login of whichever process completes the card (#122689).
    assignee = conn.execute("SELECT assignee FROM tasks WHERE id=?", (task_id,)).fetchone()["assignee"]
    evidence = metadata.get("local_ci_evidence") if isinstance(metadata, dict) else None
    local_acceptance_task_id = None
    if isinstance(metadata, dict):
        local_acceptance_task_id = (metadata.get("local_acceptance_task_id")
                                    or metadata.get("local_acceptance_card")
                                    or metadata.get("evidence_task_id"))
    return snapshot, _collect_acceptance(
        contract, published_pr, assignee, local_ci_evidence=evidence,
        conn=conn, local_acceptance_task_id=local_acceptance_task_id,
    )


def record_acceptance(conn, task_id, acceptance):
    """Called under complete_task's write_txn, before its terminal UPDATE."""
    from hermes_cli.kanban_db import _append_event
    snapshot, receipt = acceptance
    if _snapshot(conn, task_id) != snapshot:
        return False
    _append_event(conn, task_id, "pr_acceptance", receipt, run_id=snapshot[0])
    if not receipt["ok"]:
        detail = f"PR acceptance {receipt['classification']}: {receipt.get('detail', '')} {receipt['recovery']}"
        conn.execute("UPDATE tasks SET last_failure_error=? WHERE id=?", (detail, task_id))
    return receipt["ok"]


def record_local_acceptance(conn, task_id, *, pr_url, head_sha, local_ci_evidence,
                           assignee=None, profile_home=None):
    """Governed recorder for an independent local acceptance receipt.

    Resolves the GitHub PR/review basis as the assignee profile, validates the
    supplied local CI evidence, and appends a single ``pr_acceptance`` event
    with classification ``no_required_checks`` on success. On any validation
    failure no event is appended and the returned receipt has ``ok=False``.
    """
    from hermes_cli.kanban_db import _append_event
    from hermes_cli.kanban_db_connect import write_txn
    from hermes_cli.kanban_pr_acceptance import (
        _PR, _SHA, _api, _current_pr, _local_acceptance_basis,
        _validated_no_required_evidence, _assignee_profile_home,
        _GateAuthError, _default_base, _normalize_family,
    )

    receipt = {"ok": False, "classification": "missing", "head_sha": head_sha,
               "pr_url": pr_url, "checks": [],
               "recovery": ("Record equivalent exact-head local evidence and the eligible acceptance basis, "
                            "then retry completion.")}

    # Task must exist and not already be PR-bound.
    row = conn.execute(
        "SELECT id, completion_contract, assignee, status FROM tasks WHERE id=?", (task_id,)
    ).fetchone()
    if row is None:
        receipt["detail"] = f"Task {task_id!r} not found."
        return receipt
    contract = row["completion_contract"]
    if isinstance(contract, str) and _PR.fullmatch(contract):
        receipt["detail"] = "Task is already PR-bound; cannot record local acceptance on it."
        return receipt
    if assignee is None:
        assignee = row["assignee"]

    # Resolve profile home for GitHub reads as the assignee.
    try:
        if profile_home is None and assignee:
            profile_home = _assignee_profile_home(assignee)
    except _GateAuthError as exc:
        receipt.update(classification="auth",
                       detail=f"assignee profile {assignee!r} cannot be resolved for GitHub reads ({exc})")
        return receipt

    # Validate PR url / head sha shape.
    match = _PR.fullmatch(pr_url or "")
    if not match or not (isinstance(head_sha, str) and _SHA.fullmatch(head_sha)):
        receipt["detail"] = "Invalid pr_url or head_sha."
        return receipt
    repo, number = match.group(1), int(match.group(2))

    # GitHub reads: PR + independent acceptance basis.
    try:
        endpoint = f"repos/{repo}/pulls/{number}"
        current = _api(endpoint, profile_home=profile_home)
        branch = (current.get("base") or {}).get("ref")
        if not _current_pr(current, head_sha, branch):
            receipt.update(classification="stale",
                           detail="PR head/base changed; retry against the current head.")
            return receipt
        basis = _local_acceptance_basis(repo, number, current, head_sha, profile_home)
    except _GateAuthError as exc:
        login = f"assignee profile {assignee!r}'s gh login" if assignee else "the ambient gh login"
        receipt.update(classification="auth",
                       detail=f"GitHub refused the acceptance read ({exc}) as {login}; "
                              "fix that profile's GitHub credentials/access to the repository, then retry.")
        return receipt
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, IndexError):
        receipt.update(classification="infra",
                       detail="GitHub acceptance evidence unavailable or incomplete; check gh authentication/API access and retry.")
        return receipt

    if not basis or basis.get("kind") != "independent_accept":
        receipt["detail"] = ("No eligible independent exact-head APPROVED review basis on this PR; "
                             "an APPROVED review at the exact head is required.")
        return receipt

    reviewer_family = _normalize_family(basis.get("reviewer_family"))
    author_family = _normalize_family(basis.get("author_family", basis.get("implementer_family")))
    if reviewer_family is None or author_family is None or reviewer_family == author_family:
        receipt["detail"] = (
            "No eligible different-family exact-head APPROVED review basis on this PR; "
            "trusted reviewer/implementer family provenance is required."
        )
        return receipt
    basis = dict(basis)
    basis["reviewer_family"] = reviewer_family
    basis["implementer_family"] = author_family

    # Validate local CI evidence.
    validated = _validated_no_required_evidence(local_ci_evidence, head_sha)
    if validated is None:
        receipt["detail"] = ("No repository-required checks are configured; complete local evidence for the exact head "
                             "is required.")
        return receipt

    # Recheck base stability for the independent review.
    try:
        recheck = _api(f"repos/{repo}/pulls/{number}", profile_home=profile_home)
    except _GateAuthError as exc:
        receipt.update(classification="auth", detail=f"GitHub refused the acceptance read ({exc}).")
        return receipt
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, IndexError):
        receipt.update(classification="infra", detail="GitHub acceptance evidence unavailable or incomplete.")
        return receipt
    if (recheck.get("base", {}).get("sha") != current.get("base", {}).get("sha")
            or not _default_base(recheck)):
        receipt.update(classification="stale", detail="PR base changed while collecting review evidence; retry.")
        return receipt

    # Build the receipt.
    receipt = {
        "ok": True,
        "classification": "no_required_checks",
        "head_sha": head_sha,
        "pr_url": pr_url,
        "required": [],
        "checks": [],
        "acceptance_basis": basis,
        "local_ci_evidence": validated,
        "recovery": ("Record equivalent exact-head local evidence and the eligible acceptance basis, then retry completion."),
    }

    # Persist under a transaction.
    try:
        with write_txn(conn):
            if conn.execute("SELECT 1 FROM tasks WHERE id=?", (task_id,)).fetchone() is None:
                receipt["ok"] = False
                receipt["classification"] = "missing"
                receipt["detail"] = f"Task {task_id!r} not found."
                return receipt
            _append_event(conn, task_id, "pr_acceptance", receipt)
    except Exception:
        receipt["ok"] = False
        receipt["classification"] = "infra"
        receipt["detail"] = "Failed to persist acceptance receipt."
        return receipt

    return receipt
