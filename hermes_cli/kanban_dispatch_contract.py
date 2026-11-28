"""Dispatch contract preflight: a rollback line on live-data cards, and a contract file in the target repo.

Runs on every dispatch tick for a ``ready`` card, BEFORE the claim, so a card
that edits live data with no way back, or that writes into a git repo with no
project contract, is parked ``blocked`` (``block_kind='capability'``) with one
comment naming every failure. No worker is spawned, no run row is opened, and
``consecutive_failures`` is never touched.

Declarations are body lines (a fenced ``kanban-prerequisites`` block works
identically, because the scan is line-based, one declaration per line)::

    Live data: the prod Postgres `orders` table
    Rollback: pg_restore -d orders /backups/orders-2026-11-26.dump

``Live data:`` (or ``Touches live data:``) marks the card as live-data; a value
in ``no``/``none``/``false`` says it is not. A live-data card must carry a
``Rollback:`` line (also ``Rollback path|command|plan|steps|procedure:``) with a
real value: an empty value, ``none``, ``todo`` or a ``<placeholder>`` is refused.
Only live-data cards are asked for a rollback; a rollback line on any other card
is ignored.

The repo check derives the target repository from the card's own workspace.
``scratch`` is never a repo target. ``dir``/``worktree`` resolve the git toplevel
of ``workspace_path`` (for a worktree with no path, the board's
``default_workdir``) and require a readable, non-empty contract file there.
Hermes's own context-file priority decides which file: ``AGENTS.md`` is
authoritative when present; when it is missing, ``.hermes.md``/``HERMES.md`` is
accepted as the repo contract. A path outside any git repository has no repo
contract to check and is skipped, which is the same rule as ``scratch``.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

# ``blocked`` event reason. Kept distinct from the prerequisite preflight so a
# consumer can tell which gate parked the card.
REASON = "dispatch_contract"
COMMENT_AUTHOR = "dispatch-contract"

# A ``Live data:`` value in this set means the card does not touch live data.
_NO_LIVE_VALUES = frozenset({
    "", "no", "none", "false", "n/a", "na", "not applicable", "no live data",
    "does not touch live data", "false - no live data",
})

# A ``Rollback:`` value in this set (after normalisation) is a placeholder, not
# a plan: the rule is "if there is no rollback, the card does not run".
_PLACEHOLDER_VALUES = frozenset({
    "", "none", "n/a", "na", "no", "tbd", "todo", "unknown", "-", "--", "...",
    "?", "??", "no rollback", "no rollback needed", "not needed", "not applicable",
})

_LIVE_DATA_LABELS = frozenset({"live-data", "live data", "touches live data", "touches-live-data"})
_ROLLBACK_LABEL_RE = re.compile(r"^rollback(?:[ -](?:line|path|command|plan|step|steps|procedure))?$")

# Hermes project context files: ``AGENTS.md`` is the repo contract this gate is
# named for; ``.hermes.md``/``HERMES.md`` is accepted only when it is missing
# (Hermes itself loads ``.hermes.md`` first, so a repo that has it IS contracted).
_CONTRACT_FILE = "AGENTS.md"
_MASKING_FILES = (".hermes.md", "HERMES.md")


@dataclass(frozen=True)
class ContractFailure:
    """One unmet dispatch-contract item, with the remedy in ``error``."""

    kind: str  # "live-data" | "rollback" | "repo"
    value: str
    error: str

    def as_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "value": self.value, "error": self.error}


# ---------------------------------------------------------------------------
# Declaration parsing (line-based: body text and fenced blocks read the same)
# ---------------------------------------------------------------------------

def _normalise_label(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip("*`_ ").lower().replace("_", "-"))


def _normalise_value(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip("`*_ ")).strip().rstrip(".").lower()


def _declaration(raw: str) -> Optional[tuple[str, str]]:
    """``(label, value)`` for one ``Label: value`` body line, else ``None``."""
    text = raw.strip()
    if not text or text.startswith(("#", ">")):
        return None
    if text[:2] in ("- ", "* ", "+ "):
        text = text[2:].strip()
    label, sep, value = text.partition(":")
    if not sep:
        return None
    return _normalise_label(label), value.strip("*` ").strip()


def _declarations(body: Optional[str]) -> Iterator[tuple[str, str]]:
    for raw in (body or "").splitlines():
        declaration = _declaration(raw)
        if declaration is not None:
            yield declaration


def is_contract_label(label: str) -> bool:
    """True when ``label`` is a dispatch-contract declaration, not a prerequisite.

    Both preflights read the same ``kanban-prerequisites`` fence; the card
    prerequisite parser skips these labels instead of failing them closed.
    """
    normalised = _normalise_label(label)
    return normalised in _LIVE_DATA_LABELS or bool(_ROLLBACK_LABEL_RE.match(normalised))


def _is_placeholder(value: str) -> bool:
    normalised = _normalise_value(value)
    if normalised in _PLACEHOLDER_VALUES:
        return True
    if normalised.startswith("<") and normalised.endswith(">"):
        return True
    return not any(ch.isalnum() for ch in normalised)


def _live_data_failures(body: Optional[str]) -> tuple[list[str], list[ContractFailure]]:
    """``(targets, failures)``: the live-data targets the card declares."""
    targets: list[str] = []
    failures: list[ContractFailure] = []
    for label, value in _declarations(body):
        if label not in _LIVE_DATA_LABELS:
            continue
        if not _normalise_value(value):
            failures.append(ContractFailure(
                "live-data", value,
                "the live-data line names no target; write `Live data: <the store, "
                "record or path this card edits>` or `Live data: none`",
            ))
        elif _normalise_value(value) not in _NO_LIVE_VALUES:
            targets.append(value.strip())
    return targets, failures


def _rollback_values(body: Optional[str]) -> list[str]:
    return [value for label, value in _declarations(body) if _ROLLBACK_LABEL_RE.match(label)]


def _rollback_failure(targets: list[str], body: Optional[str]) -> Optional[ContractFailure]:
    if not targets:
        return None
    values = _rollback_values(body)
    if any(not _is_placeholder(value) for value in values):
        return None
    target = targets[0]
    if values:
        shown = values[-1].strip() or "(empty)"
        error = (
            f"the card edits live data ({target}) but its rollback line is a placeholder "
            f"({shown!r}); write the exact command or steps that undo the edit"
        )
    else:
        error = (
            f"the card edits live data ({target}) and carries no rollback line; write "
            "`Rollback: <the exact command or steps that undo the edit>` (a card with no "
            "rollback does not run)"
        )
    return ContractFailure("rollback", target, error)


# ---------------------------------------------------------------------------
# Target-repo contract file
# ---------------------------------------------------------------------------

def _nearest_existing(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def _git_toplevel(path: Path) -> Optional[Path]:
    from hermes_cli import kanban_db as _kb

    out = _kb._git_out(path, "rev-parse", "--show-toplevel")
    return Path(out).expanduser().resolve() if out else None


def _repo_root_for(path: Path) -> Optional[Path]:
    """The git toplevel that will contain ``path`` (which need not exist yet)."""
    base = _nearest_existing(path.expanduser())
    if base.is_file():
        base = base.parent
    return _git_toplevel(base)


def _workspace_target(task: Any, board: Optional[str]) -> tuple[Optional[Path], Optional[ContractFailure]]:
    """``(path, failure)`` for the card's target repo, or ``(None, None)`` when it has none."""
    kind = (getattr(task, "workspace_kind", None) or "scratch").strip()
    if kind == "scratch":
        return None, None
    path = (getattr(task, "workspace_path", None) or "").strip()
    if kind == "worktree" and not path:
        from hermes_cli import kanban_db as _kb

        anchor = str((_kb.read_board_metadata(board or _kb.get_current_board()) or {})
                     .get("default_workdir") or "").strip()
        if not anchor:
            return None, ContractFailure(
                "repo", "worktree",
                "workspace_kind=worktree has no workspace_path and its board has no "
                "default_workdir, so no repo (and no AGENTS.md) can be resolved; set "
                "`--workspace worktree:<absolute-repo-path>` on the card or a board "
                "default workdir",
            )
        path = anchor
    if kind not in ("dir", "worktree"):
        return None, None
    if not path:
        return None, ContractFailure(
            "repo", kind, f"workspace_kind={kind} has no workspace_path, so no repo contract can be checked",
        )
    target = Path(path).expanduser()
    if not target.is_absolute():
        return None, ContractFailure(
            "repo", path,
            f"workspace_path {path!r} is not absolute, so the target repo (and its AGENTS.md) "
            "cannot be resolved; use an absolute path",
        )
    return target, None


def _file_problem(path: Path) -> Optional[str]:
    """Why ``path`` cannot serve as the repo contract, or ``None`` when it can."""
    if not path.exists():
        return "missing"
    if not path.is_file():
        return "not a regular file"
    try:
        if not os.access(path, os.R_OK):
            raise PermissionError(13, "Permission denied")
        with open(path, "rb") as handle:
            head = handle.read(4096)
    except OSError as exc:
        return f"not readable ({exc.strerror or exc})"
    if not head.strip():
        return "empty"
    return None


def _repo_contract_failure(task: Any, board: Optional[str]) -> Optional[ContractFailure]:
    target, failure = _workspace_target(task, board)
    if failure is not None:
        return failure
    if target is None:
        return None
    root = _repo_root_for(target)
    if root is None:
        return None  # not a git repo: no repo contract exists to check (same rule as scratch)
    contract = root / _CONTRACT_FILE
    problem = _file_problem(contract)
    if problem is None:
        return None
    if problem == "missing":
        for name in _MASKING_FILES:
            alternative = root / name
            if _file_problem(alternative) is None:
                return None  # .hermes.md masks AGENTS.md: the repo IS contracted
        return ContractFailure(
            "repo", str(root),
            f"target repo {root} has no {_CONTRACT_FILE}: {contract} is missing (and no "
            f"readable {'/'.join(_MASKING_FILES)} alternative). Write the repo contract "
            "before a worker writes to this repo",
        )
    return ContractFailure(
        "repo", str(root),
        f"target repo {root} has an unusable {_CONTRACT_FILE}: {contract} is {problem}",
    )


# ---------------------------------------------------------------------------
# Evaluation + the pre-spawn gate
# ---------------------------------------------------------------------------

def evaluate(conn: sqlite3.Connection, task_id: str, *, board: Optional[str] = None) -> list[ContractFailure]:
    """Every unmet dispatch-contract item for the persisted card; ``[]`` when it passes."""
    from hermes_cli import kanban_db as _kb

    task = _kb.get_task(conn, task_id)
    if task is None:
        return []
    targets, failures = _live_data_failures(task.body)
    rollback = _rollback_failure(targets, task.body)
    if rollback is not None:
        failures.append(rollback)
    repo = _repo_contract_failure(task, board)
    if repo is not None:
        failures.append(repo)
    return failures


def refusal_text(task_id: str, failures: list[ContractFailure]) -> str:
    """The actionable comment: every failure, the remedy, and what did not happen."""
    lines = [f"Kanban dispatch refused card {task_id}: its dispatch contract is not met."]
    for failure in failures:
        lines.append(f"- [{failure.kind}] {failure.value}: {failure.error}")
    lines.append(
        "No worker was started, no run was opened and no retry budget was spent. "
        f"Fix the items above, then `hermes kanban unblock {task_id}`; the contract "
        "re-runs on the next dispatch tick."
    )
    return "\n".join(lines)


def _park(conn: sqlite3.Connection, task_id: str, failures: list[ContractFailure], *, now: Optional[int] = None) -> None:
    """Park the card ``blocked``/``capability`` with the comment and event. Caller owns the txn."""
    from hermes_cli import kanban_db as _kb

    now = int(time.time()) if now is None else now
    _kb._insert_comment(conn, task_id, COMMENT_AUTHOR, refusal_text(task_id, failures), now)
    _kb._append_event(conn, task_id, "blocked", {
        "kind": "capability",
        "status": "blocked",
        "reason": REASON,
        "failures": [failure.as_dict() for failure in failures],
    })


def refuse_dispatch(
    conn: sqlite3.Connection, task_id: str, *, board: Optional[str] = None, dry_run: bool = False,
) -> list[ContractFailure]:
    """Evaluate the contract; park the card unless ``dry_run``; return the failures.

    Called by the dispatcher before the claim (so a refusal opens no run and
    spends no retry budget) and by a dry run for its would-spawn report.
    """
    failures = evaluate(conn, task_id, board=board)
    if failures and not dry_run:
        from hermes_cli import kanban_db_connect as _kbc

        with _kbc.write_txn(conn):
            parked = conn.execute(
                "UPDATE tasks SET status = 'blocked', block_kind = 'capability', "
                "claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, "
                "worker_started_at = NULL, last_heartbeat_at = NULL "
                "WHERE id = ? AND status IN ('ready', 'todo', 'blocked', 'scheduled', 'review')",
                (task_id,),
            ).rowcount
            if parked == 1:  # never record a block that lost a race to a claim
                _park(conn, task_id, failures)
    return failures
