"""K-A1 — card contract parsing + dispatch-time preflight decisions.

Cheap read-only checks the dispatcher runs BEFORE claiming/spawning a card, so
a card whose declared contract is broken (a declared ``dir`` workspace that does
not exist on this host, a ``Preflight: code`` card with no ``Test command:``
line) is refused early with a structured reason instead of burning a worker
round in the wrong place. Imports stdlib only, so the dispatcher (and every
test) can call it without the gateway tree.

Contract markers are body lines, label case-insensitive, English canonical with
the French aliases this fleet writes:

    Preflight: code | readonly | docs | exempt | lecture seule
    Workspace: <absolute path>          (informational; the task's own
    Authorized files: <paths/globs>       workspace fields are canonical)
    Test command: <exact command>
    Verification criteria: <observable success>
    Base: snapshot | HEAD | <commit sha>   (K-A3: the isolated worktree's base)
    Snapshot files: <paths/globs>          (K-A3: a snapshot card's declared scope)

Last occurrence of each label wins (a card may restate its contract in a later
section). A card carrying no marker is legacy: only the workspace-existence
check applies, never the test-command one (old cards are not broken).
"""

from __future__ import annotations

import os
import re
from typing import Any, Optional

# Structured refusal codes: the ``preflight_refused`` task event payload and
# ``DispatchResult.preflight_blocked`` carry them, so tail/diagnostics name the fix.
REFUSE_WORKSPACE_MISSING = "workspace_missing"
REFUSE_NO_TEST_COMMAND = "no_test_command"

# ``Preflight:`` value -> normalised mode. Unknown values degrade to no marker
# (legacy behaviour), so a typo'd mode can never silently opt a card OUT of a
# declared check.
_MODE_ALIASES = {
    "code": "code",
    "readonly": "readonly",
    "read-only": "readonly",
    "read only": "readonly",
    "lecture seule": "readonly",
    "docs": "readonly",
    "exempt": "readonly",
}

_FIELD_RES = {
    "mode": re.compile(
        r"^\s*(?:[-*]\s*)?\**preflight\**\s*:\s*(?P<v>\S.*?)\s*$",
        re.IGNORECASE | re.MULTILINE),
    "test_command": re.compile(
        r"^\s*(?:[-*]\s*)?\**(?:test\s+command|commande\s+de\s+tests?)\**\s*:\s*(?P<v>\S.*?)\s*$",
        re.IGNORECASE | re.MULTILINE),
    "workspace": re.compile(
        r"^\s*(?:[-*]\s*)?\**workspace(?:\s+absolu)?\**\s*:\s*(?P<v>\S.*?)\s*$",
        re.IGNORECASE | re.MULTILINE),
    "authorized_files": re.compile(
        r"^\s*(?:[-*]\s*)?\**(?:authorized\s+files?|fichiers?\s+autorisés?)\**\s*:\s*(?P<v>\S.*?)\s*$",
        re.IGNORECASE | re.MULTILINE),
    # K-A3: the explicit base a code card wants its isolated worktree cut from —
    # ``snapshot`` (declared snapshot of the dirty checkout, see
    # kanban_card_isolation), ``HEAD`` (default), or a full commit sha.
    "base": re.compile(
        r"^\s*(?:[-*]\s*)?\**(?:base(?:\s+commit)?)\**\s*:\s*(?P<v>\S.*?)\s*$",
        re.IGNORECASE | re.MULTILINE),
    # K-A3: the uncommitted files a ``Base: snapshot`` card declares as its
    # snapshot scope. Defaults to the card's Authorized files when absent.
    "snapshot_files": re.compile(
        r"^\s*(?:[-*]\s*)?\**(?:snapshot\s+files?|fichiers?\s+snapshot)\**\s*:\s*(?P<v>\S.*?)\s*$",
        re.IGNORECASE | re.MULTILINE),
    "verification_criteria": re.compile(
        r"^\s*(?:[-*]\s*)?\**(?:verification\s+criteria|critères?\s+vérifiables?)\**\s*:\s*(?P<v>\S.*?)\s*$",
        re.IGNORECASE | re.MULTILINE),
}


def parse_contract(body: Optional[str]) -> dict[str, Optional[str]]:
    """Lenient scan of a card body's contract lines.

    Returns ``{"mode", "test_command", "workspace", "authorized_files",
    "verification_criteria", "base", "snapshot_files"}`` — each the last
    non-empty value seen for that label (None when absent). ``mode`` is
    normalised (``code``/``readonly``); a bare ``Preflight:`` with no
    recognisable value is ``None``. Never raises on odd input: a broken body
    must not take the dispatcher down with it.
    """
    fields = {name: None for name in _FIELD_RES}
    text = body or ""
    for name, rx in _FIELD_RES.items():
        matches = list(rx.finditer(text))
        if not matches:
            continue
        value = matches[-1].group("v").strip()
        fields[name] = value or None
    mode = fields.pop("mode")
    fields["mode"] = _MODE_ALIASES.get((mode or "").lower()) if mode else None
    return fields


def split_declared_paths(value: Optional[str]) -> tuple[str, ...]:
    """``"a/b.py, c/d*.py e"`` -> ``("a/b.py", "c/d*.py", "e")``.

    Comma- and/or whitespace-separated (cards are written by hand and by LLMs);
    empty tokens are dropped. Never raises.
    """
    return tuple(token for token in re.split(r"[,\s]+", value or "") if token)


def preflight_check(
    body: Optional[str],
    workspace_kind: Optional[str],
    workspace_path: Optional[str],
    *,
    exists: Optional[Any] = None,
) -> Optional[dict]:
    """Decide one card's preflight: ``None`` = accept (spawn), else a structured
    refusal payload for the ``preflight_refused`` event + dispatch result bucket.

    Rules (all read-only; nothing here creates a directory):
    - every card that declares a ``dir`` workspace path gets the existence check:
      a declared path that does not exist is refused — the dispatcher will not
      auto-create the dir and spawn a worker into a just-born empty directory
      (the confused-workspace failure that costs rounds). ``scratch`` paths are
      generated at claim time and ``worktree`` paths are created by the
      worktree resolver, so neither is checked here.
    - a card declaring ``Preflight: code`` additionally needs a non-empty
      ``Test command:`` line; read-only/docs cards (``Preflight: readonly`` and
      friends) are exempt from it, and legacy cards (no marker) are never
      checked for one.

    ``exists`` is a test seam for the filesystem probe (default
    ``os.path.exists`` on the expanded user path).
    """
    if exists is None:
        exists = os.path.exists
    kind = str(workspace_kind or "scratch")
    path = str(workspace_path).strip() if workspace_path else ""
    if kind == "dir" and path and not exists(os.path.expanduser(path)):
        return {
            "code": REFUSE_WORKSPACE_MISSING,
            "detail": (
                f"declared dir workspace '{path}' does not exist on this host; "
                "create the directory (or repoint the card) — the dispatcher "
                "refuses to spawn a worker into a just-created empty dir"
            ),
            "workspace_kind": kind,
            "workspace_path": path,
        }
    contract = parse_contract(body)
    if contract["mode"] == "code" and not contract["test_command"]:
        return {
            "code": REFUSE_NO_TEST_COMMAND,
            "detail": (
                "card declares 'Preflight: code' without a 'Test command:' line; "
                "add the exact test command to the body, or mark the card "
                "'Preflight: readonly' if it is read-only/docs work"
            ),
            "workspace_kind": kind,
            "workspace_path": path or None,
        }
    return None
