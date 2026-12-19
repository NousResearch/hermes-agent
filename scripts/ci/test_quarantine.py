#!/usr/bin/env python3
"""Schema-validated test quarantine manifest, SLA enforcement, and suite filters.

Single source of truth for test-level quarantine across CI suites:
  - ``desktop-core-e2e``: Playwright specs under ``apps/desktop/e2e/core/``
  - ``python``: pytest files / nodeids under ``tests/``

A quarantined entry moves ONLY that test (never sibling tests in the same
shard or file) from the blocking lane into a non-blocking observation pass,
bounded by a strict 14-day SLA (``MAX_TTL_DAYS``) and backed by a tracked
GitHub issue and owner.

Stdlib only: invoked directly from bare CI runners, ``repo-guards.yml``,
``e2e-desktop-core.yml``, and ``scripts/run_tests_parallel.py``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

DEFAULT_MANIFEST = Path("scripts/ci/quarantined_tests.json")
SUPPORTED_SCHEMA = 1
MAX_TTL_DAYS = 14
SUPPORTED_SUITES = frozenset({"desktop-core-e2e", "python"})

DESKTOP_CORE_PREFIX = "apps/desktop/e2e/core/"
PYTHON_PREFIX = "tests/"

_REQUIRED_ENTRY_KEYS = frozenset(
    {"suite", "test_id", "issue", "owner", "reason", "quarantined_at", "expires_at"}
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISSUE_URL_RE = re.compile(r"^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/issues/[1-9]\d*$")
_ISSUE_NUM_RE = re.compile(r"^#?[1-9]\d*$")
_OWNER_RE = re.compile(
    r"^@?[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:/[A-Za-z0-9._-]+)?$"
)
_JS_REGEX_META_RE = re.compile(r"[.*+?^${}()|[\]\\]")


@dataclass(frozen=True)
class QuarantineEntry:
    """One schema-validated quarantined test record."""

    suite: str
    test_id: str
    issue: str
    owner: str
    reason: str
    quarantined_at: date
    expires_at: date

    @property
    def file_path(self) -> str:
        """Repo-relative POSIX path to the test file referenced by ``test_id``."""
        return self.test_id.split("::", 1)[0]

    @property
    def selector(self) -> str | None:
        """Optional test-level selector after ``::`` (Playwright title or pytest node)."""
        if "::" not in self.test_id:
            return None
        return self.test_id.split("::", 1)[1]

    def is_expired(self, today: date) -> bool:
        return self.expires_at < today

    def days_remaining(self, today: date) -> int:
        return (self.expires_at - today).days


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of validating a quarantine manifest against schema, repo files, and SLA."""

    entries: tuple[QuarantineEntry, ...]
    schema_errors: tuple[str, ...]
    missing_files: tuple[str, ...]
    expired_entries: tuple[QuarantineEntry, ...]

    @property
    def has_structural_errors(self) -> bool:
        return bool(self.schema_errors or self.missing_files)

    def ok(self, *, fail_on_expired: bool = True) -> bool:
        if self.has_structural_errors:
            return False
        if fail_on_expired and self.expired_entries:
            return False
        return True


def _parse_iso_date(raw: object, field: str, label: str) -> tuple[date | None, str | None]:
    if not isinstance(raw, str) or not _ISO_DATE_RE.fullmatch(raw):
        return None, f"{label}: {field!r} must be an ISO date YYYY-MM-DD, got {raw!r}"
    try:
        return date.fromisoformat(raw), None
    except ValueError as exc:
        return None, f"{label}: invalid {field!r} date {raw!r}: {exc}"


def _parse_issue(raw: object, label: str) -> tuple[str | None, str | None]:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return f"#{raw}", None
    if isinstance(raw, str):
        text = raw.strip()
        if _ISSUE_URL_RE.fullmatch(text):
            return text, None
        if _ISSUE_NUM_RE.fullmatch(text):
            return text if text.startswith("#") else f"#{text}", None
    return None, (
        f"{label}: 'issue' must be a GitHub issue number (#123 / 123) or URL, got {raw!r}"
    )


def _validate_test_id(suite: str, raw: object, label: str) -> tuple[str | None, str | None]:
    if not isinstance(raw, str) or not raw or raw != raw.strip() or "\n" in raw or "\r" in raw:
        return None, f"{label}: 'test_id' must be a trimmed single-line string, got {raw!r}"
    if "\\" in raw:
        return None, f"{label}: 'test_id' must use forward slashes, got {raw!r}"
    file_part, sep, selector = raw.partition("::")
    if sep and not selector.strip():
        return None, f"{label}: 'test_id' has empty selector after '::': {raw!r}"
    parts = Path(file_part).parts
    if not file_part or file_part.startswith("/") or ".." in parts:
        return None, f"{label}: 'test_id' file path must be a safe repo-relative path: {raw!r}"
    if suite == "desktop-core-e2e":
        if not (file_part.startswith(DESKTOP_CORE_PREFIX) and file_part.endswith(".spec.ts")):
            return None, (
                f"{label}: desktop-core-e2e test_id must start with {DESKTOP_CORE_PREFIX!r} "
                f"and end with '.spec.ts' (optionally followed by '::<title>'), got {raw!r}"
            )
    elif suite == "python":
        if not (file_part.startswith(PYTHON_PREFIX) and file_part.endswith(".py")):
            return None, (
                f"{label}: python test_id must start with {PYTHON_PREFIX!r} "
                f"and end with '.py' (optionally followed by '::<node>'), got {raw!r}"
            )
    return raw, None


def _parse_entry(raw: object, index: int) -> tuple[QuarantineEntry | None, list[str]]:
    label = f"entries[{index}]"
    if not isinstance(raw, dict):
        return None, [f"{label}: expected JSON object, got {type(raw).__name__}"]

    errors: list[str] = []
    keys = set(raw.keys())
    missing = sorted(_REQUIRED_ENTRY_KEYS - keys)
    extra = sorted(keys - _REQUIRED_ENTRY_KEYS)
    if missing:
        errors.append(f"{label}: missing required field(s): {', '.join(missing)}")
    if extra:
        errors.append(f"{label}: unknown field(s): {', '.join(extra)}")
    if errors:
        return None, errors

    suite = raw["suite"]
    if not isinstance(suite, str) or suite not in SUPPORTED_SUITES:
        errors.append(
            f"{label}: unsupported suite {suite!r} (expected one of {sorted(SUPPORTED_SUITES)})"
        )
        test_id: str | None = None
    else:
        test_id, err = _validate_test_id(suite, raw["test_id"], label)
        if err:
            errors.append(err)

    issue, err = _parse_issue(raw["issue"], label)
    if err:
        errors.append(err)

    owner = raw["owner"]
    if not isinstance(owner, str) or not _OWNER_RE.fullmatch(owner.strip()):
        errors.append(f"{label}: 'owner' must be a GitHub handle or team slug, got {owner!r}")

    reason = raw["reason"]
    if not isinstance(reason, str) or not reason.strip():
        errors.append(f"{label}: 'reason' must be a non-empty string")

    q_date, err = _parse_iso_date(raw["quarantined_at"], "quarantined_at", label)
    if err:
        errors.append(err)
    e_date, err = _parse_iso_date(raw["expires_at"], "expires_at", label)
    if err:
        errors.append(err)

    if q_date is not None and e_date is not None:
        ttl_days = (e_date - q_date).days
        if ttl_days < 0:
            errors.append(
                f"{label}: 'expires_at' ({e_date.isoformat()}) precedes "
                f"'quarantined_at' ({q_date.isoformat()})"
            )
        elif ttl_days > MAX_TTL_DAYS:
            errors.append(
                f"{label}: quarantine TTL of {ttl_days} days exceeds maximum SLA of "
                f"{MAX_TTL_DAYS} days ({q_date.isoformat()} -> {e_date.isoformat()})"
            )

    if errors or test_id is None or issue is None or q_date is None or e_date is None:
        return None, errors

    return (
        QuarantineEntry(
            suite=suite,
            test_id=test_id,
            issue=issue,
            owner=owner.strip(),
            reason=reason.strip(),
            quarantined_at=q_date,
            expires_at=e_date,
        ),
        [],
    )


def validate_manifest_data(
    raw: object,
    *,
    repo_root: Path,
    today: date | None = None,
) -> ValidationReport:
    """Validate parsed manifest JSON against schema, file existence, and SLA expiry."""
    check_date = today if today is not None else datetime.now(UTC).date()
    if not isinstance(raw, dict):
        return ValidationReport((), ("manifest root must be a JSON object",), (), ())

    schema_errors: list[str] = []
    extra_root = sorted(set(raw.keys()) - {"schema", "entries"})
    if extra_root:
        schema_errors.append(f"manifest root has unknown key(s): {', '.join(extra_root)}")

    schema = raw.get("schema")
    if isinstance(schema, bool) or schema != SUPPORTED_SCHEMA:
        schema_errors.append(
            f"unsupported manifest schema {schema!r} (expected {SUPPORTED_SCHEMA})"
        )

    raw_entries = raw.get("entries")
    if not isinstance(raw_entries, list):
        schema_errors.append("manifest 'entries' must be a JSON array")
        return ValidationReport((), tuple(schema_errors), (), ())

    entries: list[QuarantineEntry] = []
    seen: set[tuple[str, str]] = set()
    missing_files: list[str] = []
    expired_entries: list[QuarantineEntry] = []

    for idx, item in enumerate(raw_entries):
        entry, errs = _parse_entry(item, idx)
        if errs:
            schema_errors.extend(errs)
            continue
        assert entry is not None
        if entry.quarantined_at > check_date:
            schema_errors.append(f"entries[{idx}]: 'quarantined_at' cannot be in the future ({entry.quarantined_at})")
            continue
        key = (entry.suite, entry.test_id)
        if key in seen:
            schema_errors.append(
                f"entries[{idx}]: duplicate quarantine entry for ({entry.suite}, {entry.test_id!r})"
            )
            continue
        seen.add(key)
        entries.append(entry)

        target = repo_root / entry.file_path
        if not target.is_file():
            missing_files.append(
                f"entries[{idx}]: referenced test file does not exist: {entry.file_path}"
            )
        if entry.is_expired(check_date):
            expired_entries.append(entry)

    return ValidationReport(
        entries=tuple(entries),
        schema_errors=tuple(schema_errors),
        missing_files=tuple(missing_files),
        expired_entries=tuple(expired_entries),
    )


def validate_manifest(
    manifest_path: Path,
    *,
    repo_root: Path,
    today: date | None = None,
) -> ValidationReport:
    """Read and validate a quarantine manifest file from disk."""
    if not manifest_path.is_file():
        return ValidationReport(
            (), (f"quarantine manifest not found: {manifest_path}",), (), ()
        )
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        return ValidationReport((), (f"failed to parse {manifest_path}: {exc}",), (), ())
    return validate_manifest_data(raw, repo_root=repo_root, today=today)


def load_entries(
    manifest_path: Path,
    *,
    suite: str | None = None,
    repo_root: Path | None = None,
    strict: bool = False,
) -> list[QuarantineEntry]:
    """Load validated entries from ``manifest_path`` (optionally filtered by ``suite``)."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    report = validate_manifest(manifest_path, repo_root=root)
    if strict and report.has_structural_errors:
        joined = "; ".join((*report.schema_errors, *report.missing_files))
        raise ValueError(f"invalid quarantine manifest {manifest_path}: {joined}")
    if suite is None:
        return list(report.entries)
    return [entry for entry in report.entries if entry.suite == suite]


# ── Playwright filter generation (desktop-core-e2e) ─────────────────────────


def _escape_js_regex(text: str) -> str:
    """Escape only JS RegExp metacharacters so patterns stay valid under every RegExp flag."""
    return _JS_REGEX_META_RE.sub(lambda m: f"\\{m.group(0)}", text)


def _desktop_core_rel_file(entry: QuarantineEntry) -> str:
    """Path relative to ``apps/desktop/e2e/core`` (what Playwright puts in ``titlePath``)."""
    return entry.file_path.removeprefix(DESKTOP_CORE_PREFIX)


def playwright_entry_pattern(entry: QuarantineEntry) -> str:
    """Build a JS/Python-compatible regex matching Playwright's ``titlePath.join(' ')``."""
    rel_file = _escape_js_regex(_desktop_core_rel_file(entry))
    selector = entry.selector
    if selector is None:
        return rf"(?:^|\s){rel_file}(?:\s|$)"
    # Support describe › title or :: separated segments from reporters/logs.
    segments = [seg.strip() for seg in re.split(r"\s*›\s*|::", selector) if seg.strip()]
    title_pat = r"\s+".join(_escape_js_regex(seg) for seg in segments)
    return rf"(?:^|\s){rel_file}\s+{title_pat}(?:\s+@\S+)*$"


def playwright_combined_pattern(entries: Sequence[QuarantineEntry]) -> str:
    """Combine one or more ``desktop-core-e2e`` entries into one alternation regex."""
    patterns = [playwright_entry_pattern(entry) for entry in entries if entry.suite == "desktop-core-e2e"]
    return "|".join(patterns)


def playwright_blocking_args(entries: Sequence[QuarantineEntry]) -> list[str]:
    """CLI args appended to the blocking Playwright shard command (empty when none quarantined)."""
    pattern = playwright_combined_pattern(entries)
    if not pattern:
        return []
    return ["--grep-invert", pattern]


def playwright_quarantine_args(entries: Sequence[QuarantineEntry]) -> list[str]:
    """CLI args for the non-blocking quarantine Playwright pass (empty when none quarantined).

    Includes the exact spec paths relative to ``apps/desktop`` so Playwright only loads
    the files containing quarantined tests, plus ``--grep`` for test-level precision.
    """
    scoped = [entry for entry in entries if entry.suite == "desktop-core-e2e"]
    if not scoped:
        return []
    pattern = playwright_combined_pattern(scoped)
    files = list(dict.fromkeys(entry.file_path.removeprefix("apps/desktop/") for entry in scoped))
    return ["--grep", pattern, *files]


# ── Pytest filter helpers (python) ──────────────────────────────────────────


def _norm_nodeid(value: str) -> str:
    return value.replace("\\", "/").strip()


def match_python_nodeid(nodeid: str, test_id: str) -> bool:
    """Return True when pytest ``nodeid`` is covered by quarantined ``test_id``.

    Granularity rules:
      * ``tests/a/test_x.py`` — matches every test in the file.
      * ``tests/a/test_x.py::TestCls`` — matches every method in ``TestCls``.
      * ``tests/a/test_x.py::test_fn`` — matches ``test_fn`` and all ``test_fn[...]`` cases.
      * ``tests/a/test_x.py::test_fn[case1]`` — matches only that exact parametrized case.
    """
    nid = _norm_nodeid(nodeid)
    pat = _norm_nodeid(test_id)
    if not pat:
        return False
    if "::" not in pat:
        return nid == pat or nid.startswith(pat + "::")
    if "[" in pat:
        return nid == pat
    return nid == pat or nid.startswith(pat + "[") or nid.startswith(pat + "::")


def match_any_python_nodeid(nodeid: str, test_ids: Iterable[str]) -> bool:
    return any(match_python_nodeid(nodeid, tid) for tid in test_ids)


def partition_python_entries(
    entries: Sequence[QuarantineEntry],
) -> tuple[set[str], list[str], set[str]]:
    """Return ``(whole_files, all_test_ids, referenced_files)`` for ``python`` entries."""
    whole_files: set[str] = set()
    all_ids: list[str] = []
    referenced_files: set[str] = set()
    for entry in entries:
        if entry.suite != "python":
            continue
        all_ids.append(entry.test_id)
        referenced_files.add(entry.file_path)
        if entry.selector is None:
            whole_files.add(entry.file_path)
    return whole_files, all_ids, referenced_files


def select_python_files(
    files: Sequence[Path],
    repo_root: Path,
    entries: Sequence[QuarantineEntry],
    mode: str,
) -> tuple[list[Path], list[str], int]:
    """Filter discovered Python test files for ``exclude`` or ``only`` quarantine mode.

    Returns ``(selected_files, active_test_ids_for_pytest, whole_files_excluded_count)``.
    When ``mode == "off"`` or no ``python`` entries exist, returns untouched files (or empty
    list for ``only``) and an empty ``active_test_ids`` list so child pytest runs pay zero cost.
    """
    if mode not in ("off", "exclude", "only"):
        raise ValueError(f"unsupported quarantine mode {mode!r} (expected off, exclude, only)")
    if mode == "off":
        return list(files), [], 0

    whole_files, all_ids, referenced_files = partition_python_entries(entries)
    if not all_ids:
        return ([] if mode == "only" else list(files)), [], 0

    root = repo_root.resolve()

    def _rel(path: Path) -> str:
        try:
            return path.resolve().relative_to(root).as_posix()
        except ValueError:
            return path.as_posix()

    if mode == "exclude":
        kept = [f for f in files if _rel(f) not in whole_files]
        dropped = len(files) - len(kept)
        # Only pass item-level selectors (not whole-file entries already dropped above).
        item_ids = [tid for tid in all_ids if "::" in tid]
        return kept, item_ids, dropped

    # mode == "only": keep only files referenced by quarantined entries within discovery scope.
    kept = [f for f in files if _rel(f) in referenced_files]
    return kept, all_ids, 0


# ── CLI ─────────────────────────────────────────────────────────────────────


def format_validation_errors(report: ValidationReport, *, today: date) -> list[str]:
    """Human-readable error lines for schema errors, stale files, and expired SLA entries."""
    lines: list[str] = []
    lines.extend(f"[schema] {msg}" for msg in report.schema_errors)
    lines.extend(f"[stale] {msg}" for msg in report.missing_files)
    for entry in report.expired_entries:
        overdue = (today - entry.expires_at).days
        lines.append(
            f"[expired] ({entry.suite}) {entry.test_id} expired on "
            f"{entry.expires_at.isoformat()} ({overdue}d overdue; owner {entry.owner}, "
            f"issue {entry.issue})"
        )
    return lines


def _resolve_repo_root(root_arg: Path | None) -> Path:
    return root_arg.resolve() if root_arg is not None else Path(__file__).resolve().parents[2]


def _resolve_manifest(manifest_arg: Path | None, repo_root: Path) -> Path:
    if manifest_arg is None:
        return repo_root / DEFAULT_MANIFEST
    return manifest_arg if manifest_arg.is_absolute() else repo_root / manifest_arg


def _cmd_validate(args: argparse.Namespace) -> int:
    repo_root = _resolve_repo_root(args.root)
    manifest = _resolve_manifest(args.manifest, repo_root)
    today = date.fromisoformat(args.today) if args.today else datetime.now(UTC).date()
    report = validate_manifest(manifest, repo_root=repo_root, today=today)
    lines = format_validation_errors(report, today=today)
    for line in lines:
        print(line)
    if report.ok(fail_on_expired=not args.allow_expired):
        active = len(report.entries)
        expired = len(report.expired_entries)
        suffix = f" ({expired} expired, allowed by --allow-expired)" if expired else ""
        print(f"quarantine manifest ok: {active} entr{'y' if active == 1 else 'ies'}{suffix}")
        return 0
    return 1


def _cmd_playwright_args(args: argparse.Namespace) -> int:
    repo_root = _resolve_repo_root(args.root)
    manifest = _resolve_manifest(args.manifest, repo_root)
    entries = load_entries(manifest, suite=args.suite, repo_root=repo_root, strict=True)
    cli_args = (
        playwright_blocking_args(entries)
        if args.mode == "blocking"
        else playwright_quarantine_args(entries)
    )
    for token in cli_args:
        print(token)
    return 0


def _norm_rel_path(value: str) -> str:
    return value.strip().replace("\\", "/").removeprefix("./")


def filter_entries(
    entries: Sequence[QuarantineEntry],
    *,
    prefixes: Sequence[str] = (),
    exclude_prefixes: Sequence[str] = (),
    files: Iterable[str] | None = None,
) -> list[QuarantineEntry]:
    """Filter quarantine entries by file-path prefixes, exclusions, or an explicit file list."""
    norm_prefixes = tuple(_norm_rel_path(p) for p in prefixes if _norm_rel_path(p))
    norm_excludes = tuple(_norm_rel_path(p) for p in exclude_prefixes if _norm_rel_path(p))
    allowed_files = (
        {_norm_rel_path(f) for f in files if _norm_rel_path(f)} if files is not None else None
    )

    result: list[QuarantineEntry] = []
    for entry in entries:
        path = _norm_rel_path(entry.file_path)
        if norm_prefixes and not any(path.startswith(p) for p in norm_prefixes):
            continue
        if norm_excludes and any(path.startswith(p) for p in norm_excludes):
            continue
        if allowed_files is not None and path not in allowed_files:
            continue
        result.append(entry)
    return result


def _cmd_has_entries(args: argparse.Namespace) -> int:
    repo_root = _resolve_repo_root(args.root)
    manifest = _resolve_manifest(args.manifest, repo_root)
    entries = load_entries(manifest, suite=args.suite, repo_root=repo_root, strict=True)
    allowed_files: list[str] | None = None
    if args.files_from is not None:
        if not args.files_from.is_file():
            raise ValueError(f"--files-from file not found: {args.files_from}")
        allowed_files = args.files_from.read_text(encoding="utf-8-sig").splitlines()
    matched = filter_entries(
        entries,
        prefixes=args.prefix,
        exclude_prefixes=args.exclude_prefix,
        files=allowed_files,
    )
    print("true" if matched else "false")
    return 0 if matched else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage and query the CI test quarantine manifest.")
    parser.add_argument("--root", type=Path, default=None, help="Repository root (default: checkout root)")
    parser.add_argument("--manifest", type=Path, default=None, help=f"Manifest path (default: {DEFAULT_MANIFEST})")
    sub = parser.add_subparsers(dest="command", required=True)

    val_p = sub.add_parser("validate", help="Validate manifest schema, referenced files, and SLA expiry.")
    val_p.add_argument("--today", default=None, help="Override UTC date (YYYY-MM-DD) for expiry check.")
    val_p.add_argument("--allow-expired", action="store_true", help="Warn on expired entries without failing.")

    pw_p = sub.add_parser("playwright-args", help="Print Playwright CLI args (one token per line).")
    pw_p.add_argument("--suite", default="desktop-core-e2e", choices=sorted(SUPPORTED_SUITES))
    pw_p.add_argument("--mode", required=True, choices=("blocking", "quarantine"))

    has_p = sub.add_parser("has-entries", help="Print true/false and exit 0 iff suite has quarantined entries.")
    has_p.add_argument("--suite", default=None, choices=sorted(SUPPORTED_SUITES))
    has_p.add_argument(
        "--prefix",
        action="append",
        default=[],
        help="Only match entries whose test file starts with this repo-relative prefix (repeatable).",
    )
    has_p.add_argument(
        "--exclude-prefix",
        action="append",
        default=[],
        help="Exclude entries whose test file starts with this repo-relative prefix (repeatable).",
    )
    has_p.add_argument(
        "--files-from",
        type=Path,
        default=None,
        help="Only match entries whose test file appears in this newline-delimited file list.",
    )

    args = parser.parse_args(argv)
    dispatch = {
        "validate": _cmd_validate,
        "playwright-args": _cmd_playwright_args,
        "has-entries": _cmd_has_entries,
    }
    try:
        return dispatch[args.command](args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
