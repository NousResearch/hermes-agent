"""The broken-set short-circuit for outer-timeout failures.

When an edit check fails at the service layer (a language server hangs during initialize, or the
binary is wedged), the inner spawn task is cancelled before its own handler can record the failure;
without the service-layer fallback every later edit would re-pay the full timeout.

This module verifies:
- ``_detach_broken`` adds the right key
- ``resolve_server`` short-circuits on broken keys
- a failed edit check marks its pair broken
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from agent.lsp.manager import LSPService
from agent.lsp.workspace import clear_cache
from tests.agent.lsp.test_service import _install_mock_server, check_edit
from tests.waiting import wait_until


@pytest.fixture(autouse=True)
def _clear_workspace_cache():
    clear_cache()
    yield
    clear_cache()


@pytest.fixture(autouse=True)
def _runnable_pyright(monkeypatch):
    """A pyright whose binary resolves, so only the broken set decides whether it runs."""
    gen = _install_mock_server(monkeypatch, "errors", "pyright")
    next(gen)
    yield
    next(gen, None)


async def _boom(*_a, **_k):
    raise RuntimeError("outer-timeout simulated")


def _make_git_workspace(tmp_path: Path) -> Path:
    """Build a minimal git repo with a pyproject so pyright's root resolver fires."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='t'\n", encoding="utf-8")
    return repo








def test_unrelated_project_not_affected_by_broken(tmp_path, monkeypatch):
    """Marking pyright broken for project A must NOT affect project B."""
    repo_a = _make_git_workspace(tmp_path)
    repo_b = tmp_path / "repo-b"
    repo_b.mkdir()
    (repo_b / ".git").mkdir()
    (repo_b / "pyproject.toml").write_text("[project]\nname='b'\n", encoding="utf-8")
    a_src = repo_a / "x.py"
    a_src.write_text("", encoding="utf-8")
    b_src = repo_b / "x.py"
    b_src.write_text("", encoding="utf-8")

    monkeypatch.chdir(str(repo_a))
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
    )
    try:
        svc._detach_broken(str(a_src), RuntimeError("simulated"))
        # Project A skipped.
        assert svc.resolve_server(str(a_src)).reason == "broken"
        # Project B still enabled — the broken key is per-project.
        monkeypatch.chdir(str(repo_b))
        assert svc.resolve_server(str(b_src)).runnable
    finally:
        svc.shutdown()




def test_mark_broken_handles_no_workspace_silently(tmp_path):
    """File outside any git worktree → no workspace → no key to add."""
    src = tmp_path / "orphan.py"
    src.write_text("", encoding="utf-8")
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
    )
    try:
        svc._detach_broken(str(src), RuntimeError("x"))
        assert len(svc._broken) == 0
    finally:
        svc.shutdown()


def test_failed_edit_check_marks_broken(tmp_path, monkeypatch):
    """An edit check that fails at the service layer marks the file's pair broken, so the next
    ``resolve_server`` skips it."""
    repo = _make_git_workspace(tmp_path)
    monkeypatch.chdir(str(repo))
    src = repo / "x.py"
    src.write_text("", encoding="utf-8")

    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
    )
    try:
        assert svc.resolve_server(str(src)).runnable
        with patch.object(svc, "_client_for", _boom):
            assert check_edit(svc, src).diagnostics is None

        assert ("pyright", str(repo)) in svc._broken
        assert svc.resolve_server(str(src)).reason == "broken"
    finally:
        svc.shutdown()


def test_skipped_request_on_broken_root_is_logged_at_info(tmp_path, monkeypatch, caplog):
    """A request skipped because its root is broken must leave a visible trace (#116446): at default
    levels ``log_clean`` is DEBUG, so a silently skipped file was indistinguishable from a clean one."""
    from agent.lsp import eventlog

    repo = _make_git_workspace(tmp_path)
    src = repo / "x.py"
    src.write_text("", encoding="utf-8")
    monkeypatch.chdir(str(repo))
    eventlog.reset_announce_caches()
    svc = LSPService(enabled=True, wait_mode="document", wait_timeout=2.0, install_strategy="manual")
    try:
        svc._detach_broken(str(src), RuntimeError("simulated"))
        with caplog.at_level("INFO", logger=eventlog.event_log.name):
            assert check_edit(svc, src) is None
            assert check_edit(svc, src) is None
    finally:
        svc.shutdown()
    skipped = [r for r in caplog.records if "marked broken" in r.getMessage()]
    assert [r.levelname for r in skipped] == ["INFO"]  # once per root; the repeat is DEBUG
    assert str(repo) in skipped[0].getMessage() and "x.py" in skipped[0].getMessage()


def test_broken_root_is_retried_after_broken_retry_seconds(tmp_path, monkeypatch):
    """With ``lsp.broken_retry_seconds`` set, a root poisoned by one outer-timeout failure of an edit
    check is re-tried once the window passes instead of staying dark for the process lifetime (#116446).
    The default (0) keeps the lifetime behaviour."""
    repo = _make_git_workspace(tmp_path)
    monkeypatch.chdir(str(repo))
    src = repo / "x.py"
    src.write_text("", encoding="utf-8")
    cfg = {"lsp": {"enabled": True, "wait_timeout": 1.0, "install_strategy": "manual", "broken_retry_seconds": 0.2}}
    with patch("hermes_cli.config.load_config_readonly", return_value=cfg):
        svc = LSPService.create_from_config()
    assert svc is not None
    try:
        with patch.object(svc, "_client_for", _boom):
            check_edit(svc, src)
        assert svc.resolve_server(str(src)).reason == "broken"
        assert ("pyright", str(repo)) in svc.get_status()["broken"]
        wait_until(lambda: svc.resolve_server(str(src)).runnable, timeout=5.0, what="broken pair retried")
        assert svc.get_status()["broken"] == []
    finally:
        svc.shutdown()
