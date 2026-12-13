"""HERMES_WRITE_SAFE_ROOT follows the profile a write runs for, not the process environment.

A multi-profile process keeps each served profile's ``.env`` in that profile's secret scope and
never in ``os.environ``. The safe-root guard read only ``os.environ``, so a served profile's own
root was ignored and its writes were unconfined (#136204). Profiles are bound here exactly as a
multiplexed turn binds them (``agent.runtime_scope.bind_state``), from real ``.env`` files in a
temp root.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agent.file_safety import get_write_denied_error
from agent.runtime_scope import bind_state, scope_for_profile
from agent.secret_scope import set_multiplex_active

SAFE_ROOT = "HERMES_WRITE_SAFE_ROOT"


@pytest.fixture()
def layout(tmp_path, monkeypatch):
    """A launch home with no root, a served profile confined to ``drafts/`` and a sibling with no root."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv(SAFE_ROOT, raising=False)
    drafts = tmp_path / "work" / "drafts"
    drafts.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (drafts / "escape").symlink_to(outside, target_is_directory=True)
    confined = root / "profiles" / "confined"
    sibling = root / "profiles" / "sibling"
    for home in (root, confined, sibling):
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    (confined / ".env").write_text(f"{SAFE_ROOT}={drafts}\n", encoding="utf-8")
    set_multiplex_active(True)
    yield {"tmp": tmp_path, "drafts": drafts, "outside": outside, "confined": confined, "sibling": sibling}
    set_multiplex_active(False)


def _denied(home: Path, path: str):
    with bind_state(scope_for_profile(home), hydrate_secrets=False):
        return get_write_denied_error(path)


def _outside_paths(lay) -> list[str]:
    drafts = lay["drafts"]
    return [
        str(lay["tmp"] / "x.txt"),                   # the home directory
        str(drafts / ".." / "x.txt"),               # dot-dot out of the root
        str(drafts / "escape" / "x.txt"),           # symlink inside the root pointing outside
        str(lay["outside"] / "x.txt"),
    ]


def test_served_profile_root_confines_its_writes(layout):
    for path in _outside_paths(layout):
        err = _denied(layout["confined"], path)
        assert err and "outside HERMES_WRITE_SAFE_ROOT" in err, path
    assert _denied(layout["confined"], str(layout["drafts"] / "case-01.txt")) is None


@pytest.mark.platforms("macos")
def test_served_profile_root_refuses_literal_tmp(layout):
    """macOS /tmp is a symlink to /private/tmp; the resolved target is still outside the root."""
    err = _denied(layout["confined"], "/tmp/case-01.txt")
    assert err and "outside HERMES_WRITE_SAFE_ROOT" in err


def test_sibling_without_a_root_stays_unconfined(layout):
    for path in _outside_paths(layout):
        assert _denied(layout["sibling"], path) is None, path


def test_deployment_root_still_applies_when_the_profile_sets_none(layout, monkeypatch):
    monkeypatch.setenv(SAFE_ROOT, str(layout["drafts"]))
    err = _denied(layout["sibling"], str(layout["outside"] / "x.txt"))
    assert err and "outside HERMES_WRITE_SAFE_ROOT" in err


def test_multiplexed_write_with_no_scope_bound_is_refused(layout, monkeypatch):
    monkeypatch.setenv(SAFE_ROOT, str(layout["drafts"]))
    err = get_write_denied_error(str(layout["drafts"] / "case-01.txt"))
    assert err and "no profile scope is bound" in err


def test_single_profile_process_reads_its_environment(layout, monkeypatch):
    set_multiplex_active(False)
    monkeypatch.setenv(SAFE_ROOT, os.fspath(layout["drafts"]))
    assert get_write_denied_error(str(layout["drafts"] / "case-01.txt")) is None
    err = get_write_denied_error(str(layout["outside"] / "x.txt"))
    assert err and "outside HERMES_WRITE_SAFE_ROOT" in err
