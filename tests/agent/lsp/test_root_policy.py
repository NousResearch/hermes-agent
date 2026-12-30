"""Per-root policy knobs of :class:`LSPService` (#116446): ``lsp.exclude_roots`` gates a workspace off
without disabling the server fleet-wide, and ``lsp.warmup_timeout`` gives a cold root one long wait
instead of the steady-state budget.  Both are driven through ``create_from_config`` and the production
edit-check entry point, never through the helpers.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from agent.lsp import eventlog
from agent.lsp.manager import LSPService, _client_key
from agent.lsp.servers import find_server_for_file
from agent.lsp.workspace import clear_cache
from tests.agent.lsp.test_service import _install_mock_server, check_edit


@pytest.fixture(autouse=True)
def _clear_caches():
    clear_cache()
    eventlog.reset_announce_caches()
    yield
    clear_cache()


@pytest.fixture(autouse=True)
def _runnable_pyright(monkeypatch):
    """A pyright whose binary resolves, so only the root policy decides whether it runs."""
    gen = _install_mock_server(monkeypatch, "errors", "pyright")
    next(gen)
    yield
    next(gen, None)


def _git_repo(tmp_path: Path, name: str) -> Path:
    repo = tmp_path / name
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='t'\n", encoding="utf-8")
    (repo / "x.py").write_text("", encoding="utf-8")
    return repo


def _service_from(lsp_cfg: dict) -> LSPService:
    with patch("hermes_cli.config.load_config_readonly", return_value={"lsp": {"enabled": True, **lsp_cfg}}):
        svc = LSPService.create_from_config()
    assert svc is not None
    return svc


def test_exclude_roots_skips_matching_root_only(tmp_path, monkeypatch, caplog):
    """A root matching ``lsp.exclude_roots`` never reaches the server — the edit check does not
    spawn or wait — while a sibling workspace keeps its diagnostics.  A non-list value fails closed
    (every root skipped) with a WARNING naming the expected shape instead of silently excluding nothing."""
    big = _git_repo(tmp_path, "big")
    small = _git_repo(tmp_path, "small")
    monkeypatch.chdir(str(tmp_path))
    svc = _service_from({"wait_timeout": 1.0, "install_strategy": "manual",
                         "exclude_roots": [str(tmp_path / "bi*")]})
    try:
        async def must_not_run(*_a, **_k):
            raise AssertionError("excluded root reached the server")

        with patch.object(svc, "_client_for", must_not_run), caplog.at_level("INFO", logger=eventlog.event_log.name):
            assert check_edit(svc, big / "x.py") is None
        assert svc.resolve_server(str(big / "x.py")).reason == "excluded"
        assert svc.resolve_server(str(small / "x.py")).runnable
        assert any("exclude_roots" in r.getMessage() and str(big) in r.getMessage() for r in caplog.records)
    finally:
        svc.shutdown()

    with caplog.at_level("WARNING", logger=eventlog.event_log.name):
        bad = _service_from({"install_strategy": "manual", "exclude_roots": str(big)})
    try:
        assert bad.resolve_server(str(small / "x.py")).reason == "excluded"
        warned = [r for r in caplog.records if r.levelno >= 30 and "exclude_roots" in r.getMessage()]
        assert warned and "list" in warned[0].getMessage() and "str" in warned[0].getMessage()
    finally:
        bad.shutdown()


def test_warmup_timeout_applies_to_cold_root_only(tmp_path, monkeypatch):
    """The first request against a root with no running client waits up to ``lsp.warmup_timeout``;
    once the client is up the steady-state ``wait_timeout`` applies again (#116446: a 55 s cold build
    was being cut off at the 5 s steady-state budget, then the root was poisoned)."""
    repo = _git_repo(tmp_path, "repo")
    src = repo / "x.py"
    monkeypatch.chdir(str(repo))
    svc = _service_from({"wait_timeout": 1.0, "warmup_timeout": 30.0, "install_strategy": "manual"})
    budgets: list = []

    class FakeClient:
        server_id = "pyright"
        workspace_root = str(repo)
        workspace_folders = (str(repo),)
        state = "running"
        is_running = True
        seeds_first_push = False

        async def open_file(self, *_a, **_k):
            return 1

        def document_text(self, _path):
            return None

        async def save_file(self, *_a, **_k):
            return None

        async def wait_for_diagnostics(self, *_a, timeout=None, **_k):
            budgets.append(timeout)
            return True

        def diagnostics_for(self, *_a, **_k):
            return []

        async def shutdown(self):
            return None

    fake = FakeClient()

    async def spawn(_path, _srv=None):
        return fake

    try:
        with patch.object(svc, "_get_or_spawn", spawn):
            assert check_edit(svc, src).diagnostics == []  # cold: no client registered for the root yet
            key = _client_key(find_server_for_file(str(src)), str(repo), svc._trusted(str(repo)))
            with svc._state_lock:
                svc._clients[key] = fake
            assert check_edit(svc, src).diagnostics == []  # warm
    finally:
        svc.shutdown()
    assert budgets == [30.0, 1.0]
