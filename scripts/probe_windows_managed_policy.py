#!/usr/bin/env python3
"""Read-only proof of the Windows managed-scope machine policy on a real Windows host.

Prints what Hermes resolves from ``HKLM\\SOFTWARE\\Policies\\NousResearch\\Hermes\\ManagedDir`` and,
for the policy folder (or each folder given as an argument), the owner and write grants of every
path component, plus the trust verdict. It changes no registry value, file or permission.

    scripts\\run-in-hermes-env python scripts\\probe_windows_managed_policy.py [FOLDER ...]

Exit code: 0 when every folder checked is trusted (or nothing is configured), 1 otherwise, 2 off Windows.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _describe(path: Path, mask: int) -> str:
    from hermes_cli import managed_scope as ms

    try:
        sec = ms.read_windows_security(path)
    except OSError as exc:
        return f"  {path}: unreadable ({exc})"
    writers = [f"{a.sid}:{a.mask:#x}" for a in sec.aces or ()
               if a.type == 0 and not a.flags & 0x08 and a.mask & mask]
    verdict = ms.security_problem(sec, mask, str(path)) or "ok"
    return f"  {path}: owner={sec.owner} reparse={sec.reparse} write-grants={writers or 'none'} -> {verdict}"


def _report(folder: Path) -> bool:
    from hermes_cli import managed_scope as ms

    print(f"folder {folder}")
    for ancestor in reversed(folder.parents):
        print(_describe(ancestor, ms.ANCESTOR_WRITE))
    if not folder.is_dir():
        print("  (missing: no managed scope)")
        return True
    def inspect(path):
        sec = ms.read_windows_security(path)
        if path == folder or folder in path.parents:
            print(_describe(path, ms.OBJECT_WRITE))
        return sec

    problem = ms.validate_policy_dir(folder, inspect)
    print(f"  verdict: {'trusted' if problem is None else 'REFUSED: ' + problem}")
    return problem is None


def main(argv: list[str]) -> int:
    if sys.platform != "win32":
        print("Windows only.")
        return 2
    os.environ.pop("PYTEST_CURRENT_TEST", None)
    from hermes_cli import managed_scope as ms

    found = ms.read_windows_policy()
    print(f"policy {ms.POLICY_SOURCE}: {'not set' if found is None else repr(found[0]) + f' (type {found[1]})'}")
    if found is not None:
        print(f"  key: {ms.security_problem(found[2], ms.REGISTRY_WRITE, 'registry key') or 'ok'}")
    policy = ms.machine_policy()
    print(f"machine_policy(): {policy}")
    print(f"get_managed_dir(): {ms.get_managed_dir()}  (HERMES_MANAGED_DIR={os.environ.get('HERMES_MANAGED_DIR', '')!r})")
    if policy and policy.problem:
        return 1
    folders = [Path(a) for a in argv] or ([policy.path] if policy and policy.path else [])
    return 0 if all([_report(f) for f in folders]) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
