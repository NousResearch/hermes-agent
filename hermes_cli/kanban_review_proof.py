"""K-A2 — proof gate for review handoffs.

A card that declares code work (``Preflight: code``) — or a handoff that
declares the files it changed (``metadata["changed_files"]``) — must carry the
proof that was actually executed before it can enter the review column:

* ``changed_files`` — non-empty list of the files the run touched;
* ``checks_run``   — non-empty: each entry the exact command that was run and
  its result, or a reference to the captured output;
* ``limits``       — what this verification does NOT cover.

Read-only / docs / tests-only cards list no files, but they must name their
proof type explicitly (``checks_run=["none: lecture seule — <what was
inspected>"]``) so the handoff says which kind of evidence it is instead of
staying silent. A legacy card (no contract marker) whose handoff declares no
file change keeps the old behaviour: the gate never invents a result, it only
refuses a handoff that claims work without proof.

The module is stdlib-only and side-effect free — it reads the card body and
the handoff metadata and returns a refusal payload (or ``None``).
"""

from __future__ import annotations

from typing import Any, Optional

from hermes_cli.kanban_card_preflight import parse_contract

# Refusal codes — one per missing piece of proof; the
# ``review_proof_refused`` task event payload carries the code.
REFUSE_CHANGED_FILES_INVALID = "changed_files_invalid"
REFUSE_CHANGED_FILES_MISSING = "changed_files_missing"
REFUSE_CHECKS_RUN_MISSING = "checks_run_missing"
REFUSE_LIMITS_MISSING = "limits_missing"
REFUSE_PROOF_MARKER_MISSING = "proof_marker_missing"
REFUSE_CODE_PROOF_MISSING = "code_proof_missing"

# An explicit "no executed check" marker: the read-only / docs / tests-only
# proof TYPE. It never stands in for an executed check on a code handoff.
PROOF_MARKER_PREFIXES = ("none:", "aucun:", "aucune:")

# Keys a handoff may use to declare the limits of its verification.
LIMITS_KEYS = ("limits", "limites", "limit")

_MISSING = object()


def _entry_text(entry: Any) -> str:
    """One evidence entry as text: a string as-is, a dict as ``key=value`` pairs."""
    if isinstance(entry, str):
        return entry.strip()
    if isinstance(entry, dict):
        parts = [
            f"{key}={str(value).strip()}"
            for key, value in entry.items()
            if isinstance(value, (str, int, float, bool)) and str(value).strip()
        ]
        return " | ".join(parts)
    if isinstance(entry, (int, float, bool)):
        return str(entry)
    return ""


def _is_marker(text: str) -> bool:
    """True when the entry is an explicit "no executed check" marker."""
    lowered = text.strip().lower()
    return any(lowered.startswith(prefix) for prefix in PROOF_MARKER_PREFIXES)


def _normalize_checks(value: Any) -> tuple[list[str], list[str]]:
    """``(substantive entries, marker entries)`` from a ``checks_run`` value.

    A substantive entry is evidence that something ran (a command and its
    result, or a reference to the captured output). A marker entry only states
    the proof TYPE (``none: lecture seule — ...``).
    """
    if value is None:
        return [], []
    items = value if isinstance(value, list) else [value]
    substantive: list[str] = []
    markers: list[str] = []
    for item in items:
        text = _entry_text(item)
        if not text:
            continue
        (markers if _is_marker(text) else substantive).append(text)
    return substantive, markers


def _normalize_changed_files(value: Any) -> tuple[list[str], bool]:
    """``(file paths, malformed?)`` from a ``changed_files`` value."""
    if isinstance(value, str):
        text = value.strip()
        return ([text], False) if text else ([], False)
    if isinstance(value, list):
        files = [text for text in (_entry_text(item) for item in value) if text]
        return files, False
    return [], True


def _limits_declared(metadata: dict) -> bool:
    """True when the handoff states the limits of its verification."""
    for key in LIMITS_KEYS:
        value = metadata.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            if value.strip():
                return True
            continue
        if isinstance(value, (list, tuple, dict)):
            if len(value) > 0:
                return True
            continue
        return True
    return False


def _refusal(
    code: str,
    mode: Optional[str],
    files: list[str],
    checks: list[str],
    detail: str,
    required: list[str],
) -> dict:
    """The refusal payload: stable code + actionable detail + what is missing."""
    return {
        "code": code,
        "detail": detail,
        "required": list(required),
        "mode": mode,
        "changed_files": list(files),
        "checks_run": list(checks),
    }


def _code_refusal(
    mode: Optional[str],
    files: list[str],
    checks: list[str],
    metadata: dict,
) -> Optional[dict]:
    """Code handoff: changed_files + checks_run + limits, else a refusal payload."""
    missing: list[str] = []
    if not files:
        missing.append("changed_files")
    if not checks:
        missing.append("checks_run")
    if not _limits_declared(metadata):
        missing.append("limits")
    if not missing:
        return None
    code = (
        {
            "changed_files": REFUSE_CHANGED_FILES_MISSING,
            "checks_run": REFUSE_CHECKS_RUN_MISSING,
            "limits": REFUSE_LIMITS_MISSING,
        }.get(missing[0], REFUSE_CODE_PROOF_MISSING)
        if len(missing) == 1
        else REFUSE_CODE_PROOF_MISSING
    )
    return _refusal(
        code,
        mode,
        files,
        checks,
        "review handoff refused — proof of execution missing: "
        + ", ".join(missing)
        + ". This card declares file changes, so the handoff must carry: changed_files "
        "(the files you touched), checks_run (the exact commands you ran and their "
        "results, or a reference to the captured output) and limits (what this "
        "verification does NOT cover). The card stays with you; nothing was changed.",
        missing,
    )


def review_proof_check(body: Optional[str], metadata: Optional[dict]) -> Optional[dict]:
    """Decide one review handoff's proof. ``None`` = accept; else a refusal payload.

    The payload is ``{"code", "detail", "required", "mode", "changed_files",
    "checks_run"}``: ``code`` is the stable refusal code, ``detail`` is the
    actionable message shown to the implementer, ``required`` names the
    metadata keys the handoff is missing, ``mode`` is the card contract mode
    (``code`` / ``readonly`` / ``None`` for a legacy card).
    """
    meta = metadata if isinstance(metadata, dict) else {}
    mode = parse_contract(body).get("mode")

    raw_files = meta.get("changed_files", _MISSING)
    declares_files = raw_files is not _MISSING and raw_files is not None
    files: list[str] = []
    if declares_files:
        files, malformed = _normalize_changed_files(raw_files)
        if malformed:
            return _refusal(
                REFUSE_CHANGED_FILES_INVALID,
                mode,
                [],
                [],
                "metadata['changed_files'] must be a list of file paths (a single path "
                f"string is accepted), got {type(raw_files).__name__} — fix the handoff "
                "metadata and request review again. The card stays with you; nothing "
                "was changed.",
                ["changed_files"],
            )

    substantive, markers = _normalize_checks(meta.get("checks_run"))

    # An explicitly empty checks list is a bug in every mode: the handoff
    # declared the proof field and left it empty.
    if (
        "checks_run" in meta
        and meta.get("checks_run") is not None
        and not substantive
        and not markers
    ):
        return _refusal(
            REFUSE_CHECKS_RUN_MISSING,
            mode,
            files,
            [],
            "metadata['checks_run'] is empty — a review handoff must say what was "
            "executed (the exact command and its result, or a reference to the captured "
            "output), or mark its proof type explicitly (checks_run=['none: lecture "
            "seule — <what you inspected>']). The card stays with you; nothing was "
            "changed.",
            ["checks_run"],
        )

    if mode == "code" or (declares_files and files):
        return _code_refusal(mode, files, substantive, meta)

    if mode == "readonly" or (declares_files and not files):
        if substantive or markers:
            return None
        return _refusal(
            REFUSE_PROOF_MARKER_MISSING,
            mode,
            files,
            markers,
            "this card is read-only / docs / tests-only: the handoff must name its proof "
            "type explicitly — metadata checks_run=['none: lecture seule — <what you "
            "inspected>'] — or list the checks you actually ran. The card stays with "
            "you; nothing was changed.",
            ["checks_run"],
        )

    # Legacy card, no file-change claim: unchanged behaviour.
    return None
