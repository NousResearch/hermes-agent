#!/usr/bin/env python3
"""PR shift-left deflake selection and reporting for Desktop core E2E specs.

Extracted from ``scripts/ci/classify_changes.py`` so the lane classifier stays
focused on diff-to-lane routing while this module owns:

* parsing ``path`` / ``path<TAB>previous`` / ``path<TAB>previous<TAB>status``
  diff lines into :class:`ChangedFile` entries;
* selecting existing added, modified, or renamed
  ``apps/desktop/e2e/core/*.spec.ts`` files on non-release ``pull_request``
  events (excluding deleted/unchanged files, ``*.unit.test.ts``, helpers,
  nested directories, and names holding control characters);
* capping large refactors/renames so the PR stress pass skips cleanly with a
  ``::notice::`` and ``$GITHUB_STEP_SUMMARY`` explanation instead of blowing
  past runner timeouts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import NamedTuple

# The compare API lists at most this many files and drops the rest without saying so.
COMPARE_FILE_CAP = 300

# Stress-running each spec 5x sequentially on one runner takes ~1-4 min per spec; above
# this cap a mass refactor/rename PR skips the stress pass with a clear notice so it never
# blows past runner timeouts.
CORE_E2E_SPEC_PREFIX = "apps/desktop/e2e/core/"
CORE_E2E_SPEC_SUFFIX = ".spec.ts"
MAX_CORE_E2E_DEFLAKE_SPECS = 6
_NON_EXISTING_STATUSES = frozenset({"removed", "unchanged"})


class ChangedFile(NamedTuple):
    """One file entry from a PR diff line.

    Accepted stdin line shapes:
    - ``path`` (legacy / manual)
    - ``path<TAB>previous_path`` (legacy rename)
    - ``path<TAB>previous_path<TAB>status`` (GitHub compare / PR files API)
    """

    path: str
    previous_path: str | None = None
    status: str | None = None


class CoreE2EDeflakeSelection(NamedTuple):
    """PR shift-left deflake selection for touched ``apps/desktop/e2e/core/*.spec.ts`` files."""

    specs: tuple[str, ...] = ()
    skipped_reason: str = ""
    touched_count: int = 0

    @property
    def enabled(self) -> bool:
        return bool(self.specs)


def _is_core_e2e_spec(path: str) -> bool:
    if not path.startswith(CORE_E2E_SPEC_PREFIX) or not path.endswith(CORE_E2E_SPEC_SUFFIX):
        return False
    if path.endswith(".unit.test.ts"):
        return False
    rel = path[len(CORE_E2E_SPEC_PREFIX):]
    if not rel or rel == CORE_E2E_SPEC_SUFFIX or "/" in rel or "\\" in rel:
        return False
    # The job passes each spec as an anchored filter on one line of its own, so only control
    # characters (a tab or newline would split that line) keep a spec out of the gate.
    return not any(ord(ch) < 32 for ch in rel)


def parse_changed_files(lines: list[str]) -> list[ChangedFile]:
    """Parse raw stdin diff lines into structured :class:`ChangedFile` entries."""
    entries: list[ChangedFile] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line.strip():
            continue
        parts = line.split("\t")
        # A trailing space in a Git path can distinguish it from an untouched spec.
        path = parts[0]
        if not path:
            continue
        previous_path = (parts[1] or None) if len(parts) >= 2 else None
        status = parts[2].strip().lower() or None if len(parts) >= 3 else None
        entries.append(ChangedFile(path=path, previous_path=previous_path, status=status))
    return entries


def select_core_e2e_deflake_specs(
    entries: list[ChangedFile],
    *,
    event_name: str,
    release: bool = False,
    max_specs: int = MAX_CORE_E2E_DEFLAKE_SPECS,
    compare_file_cap: int = COMPARE_FILE_CAP,
    repo_root: Path | None = None,
) -> CoreE2EDeflakeSelection:
    """Select existing added/modified ``apps/desktop/e2e/core/*.spec.ts`` files for PR deflake.

    Active only on non-release ``pull_request`` events. Push to ``main``, manual
    dispatches, and release runs return an empty selection (releases and dispatches
    already run the full sharded core E2E suite).
    """
    if release or event_name != "pull_request" or not entries:
        return CoreE2EDeflakeSelection()

    matched: set[str] = set()
    for entry in entries:
        if entry.status in _NON_EXISTING_STATUSES:
            continue
        if not _is_core_e2e_spec(entry.path):
            continue
        if entry.status is None and repo_root is not None and not (repo_root / entry.path).is_file():
            continue
        matched.add(entry.path)

    sorted_specs = tuple(sorted(matched))
    if len(entries) >= compare_file_cap:
        if not sorted_specs:
            return CoreE2EDeflakeSelection()
        return CoreE2EDeflakeSelection(
            skipped_reason=(
                f"PR touched at least {compare_file_cap} files (GitHub compare API cap); "
                "skipping PR Desktop core E2E deflake stress pass."
            ),
            touched_count=len(sorted_specs),
        )
    if not sorted_specs:
        return CoreE2EDeflakeSelection()
    if len(sorted_specs) > max_specs:
        return CoreE2EDeflakeSelection(
            skipped_reason=(
                f"PR touched {len(sorted_specs)} Desktop core E2E specs "
                f"(cap: {max_specs}); skipping PR --repeat-each 5 deflake stress pass "
                "to avoid runner timeouts on large refactors/renames."
            ),
            touched_count=len(sorted_specs),
        )
    return CoreE2EDeflakeSelection(specs=sorted_specs, touched_count=len(sorted_specs))


def deflake_outputs(selection: CoreE2EDeflakeSelection) -> dict[str, str]:
    """Serialize a selection into ``GITHUB_OUTPUT`` key/value pairs."""
    return {
        "desktop_core_deflake": str(selection.enabled).lower(),
        "desktop_core_deflake_specs": json.dumps(list(selection.specs)) if selection.enabled else "",
    }


def report_deflake_selection(selection: CoreE2EDeflakeSelection) -> None:
    """Emit skip notice and write ``$GITHUB_STEP_SUMMARY`` details when applicable."""
    if selection.skipped_reason:
        print(f"::notice::{selection.skipped_reason}")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path or (not selection.enabled and not selection.skipped_reason):
        return
    lines = ["### Desktop core E2E PR deflake\n"]
    if selection.skipped_reason:
        lines.append(f"- **Skipped:** {selection.skipped_reason}\n")
        lines.append(
            "- To stress-test specific specs locally:\n"
            "  ```sh\n"
            "  cd apps/desktop && xvfb-run -a pnpm exec playwright test "
            "-c e2e/core/playwright.config.ts --repeat-each=5 --retries=0 e2e/core/<spec>.spec.ts\n"
            "  ```\n"
        )
    else:
        spec_list = ", ".join(f"`{spec}`" for spec in selection.specs)
        lines.append(
            f"- **Selected ({len(selection.specs)} spec(s), `--repeat-each=5 --retries=0`):** "
            f"{spec_list}\n"
        )
    with open(summary_path, "a", encoding="utf-8") as fh:
        fh.writelines(lines)
