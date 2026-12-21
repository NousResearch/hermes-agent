"""Leftovers of a migrated PC (#125437 M): a user-level HERMES_HOME pinned to a profile folder and a
profile-local hermes.exe first on PATH, which made every update run as, and from, the wrong place."""
from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.mark.platforms("windows")
def test_doctor_names_a_pinned_profile_home_and_a_profile_local_hermes_first_on_path(tmp_path, monkeypatch):
    from hermes_cli import doctor, doctor_platform

    root = Path(os.environ["HERMES_HOME"])
    profile = root / "profiles" / "work"
    (profile / "bin").mkdir(parents=True)
    (profile / "config.yaml").write_text("{}\n", encoding="utf-8")
    stale = profile / "bin" / "hermes.exe"
    stale.write_bytes(b"MZ")  # a copied old launcher; never run
    monkeypatch.setenv("PATH", f"{profile / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}")
    # HKCU\\Environment is the user's real registry: its reader stands in for the pinned value, written the way
    # an expandable (REG_EXPAND_SZ) value comes back from it: unexpanded.
    monkeypatch.setenv("HERMES_PROBE_ROOT", str(root))
    pinned = r"%HERMES_PROBE_ROOT%\profiles\work"
    monkeypatch.setattr(doctor_platform, "_user_env_hermes_home", lambda: pinned, raising=False)

    checks = [check for _title, check in doctor.DOCTOR_CHECKS
              if "profile" in check.__name__ or "command" in check.__name__]
    issues = [issue for check in checks for issue in check(False).manual_issues
              if str(profile).lower() in issue.lower() or pinned in issue]

    assert any(f"HERMES_HOME={pinned}" in issue and "hermes -p work" in issue for issue in issues), issues
    assert any(str(stale).lower() in issue.lower() and "PATH" in issue for issue in issues), issues  # which: .EXE
