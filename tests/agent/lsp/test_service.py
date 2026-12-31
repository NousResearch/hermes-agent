"""LSPService driven through ``start_edit_check`` (the write path's entry) against the mock LSP server."""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

from agent.lsp.manager import LSPService
from agent.lsp.servers import (
    SERVERS,
    ServerContext,
    ServerDef,
    SpawnSpec,
)
from tests.waiting import wait_until


MOCK_SERVER = str(Path(__file__).parent / "_mock_lsp_server.py")


def check_edit(svc: LSPService, path, *, pre_text=None, post_text=None, timeout: float = 30.0):
    """Run one ``start_edit_check`` to completion: its CheckResult, or None when no server checks ``path``.
    ``post_text`` defaults to the file's content (the edit already landed on disk)."""
    post = Path(path).read_text(encoding="utf-8") if post_text is None else post_text
    future = svc.start_edit_check(str(path), pre_text=pre_text, post_text=post)
    return None if future is None else future.result(timeout=timeout)


def _install_mock_server(
    monkeypatch, script: str | list[str] = "errors", server_id: str = "pyright"
):
    """Replace one registered server with a wrapper that spawns the mock.

    We reuse ``pyright`` so .py files route to it.  This keeps the
    test free of any LSP toolchain dependency.
    """
    target_index = next(i for i, s in enumerate(SERVERS) if s.server_id == server_id)
    original = SERVERS[target_index]
    scripts = [script] if isinstance(script, str) else script
    spawn_count = {"value": 0}

    def _spawn(root: str, ctx: ServerContext) -> SpawnSpec:
        index = min(spawn_count["value"], len(scripts) - 1)
        spawn_count["value"] += 1
        env = {"MOCK_LSP_SCRIPT": scripts[index]}
        return SpawnSpec(
            command=[sys.executable, MOCK_SERVER],
            workspace_root=root,
            cwd=root,
            env=env,
            initialization_options={},
        )

    replacement = ServerDef(
        server_id=server_id,
        extensions=original.extensions,
        resolve_root=lambda fp, ws: ws,  # always use workspace root
        build_spawn=_spawn,
        seed_first_push=False,
        description="mock " + server_id,
    )
    # Patch the SERVERS list element directly + restore on teardown.
    SERVERS[target_index] = replacement

    yield spawn_count

    SERVERS[target_index] = original


@pytest.fixture
def mock_pyright(monkeypatch, tmp_path):
    """Install the mock as ``pyright`` and create a fake git workspace."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "pyproject.toml").write_text("")  # so pyright's root resolver finds it
    monkeypatch.chdir(str(repo))
    gen = _install_mock_server(monkeypatch, "errors", "pyright")
    next(gen)
    yield repo
    try:
        next(gen)
    except StopIteration:
        pass


@pytest.fixture
def mock_pyright_silent(monkeypatch, tmp_path):
    """Install the silent mock as ``pyright`` (never pushes diagnostics).

    The silent server accepts the open but never publishes diagnostics
    for the pre-edit content and rejects the pull channel, so the
    baseline snapshot has to wait out its full budget — exactly the
    slow-server shape from the wait_timeout report.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "pyproject.toml").write_text("")
    monkeypatch.chdir(str(repo))
    gen = _install_mock_server(monkeypatch, "silent", "pyright")
    next(gen)
    yield repo
    try:
        next(gen)
    except StopIteration:
        pass


def test_edit_check_honors_wait_timeout(mock_pyright_silent, monkeypatch):
    """The verdict wait uses ``lsp.wait_timeout``, not the client's 5s fallback: the silent mock never
    answers, so the check reports no verdict after exactly that budget."""
    repo = mock_pyright_silent
    f = repo / "x.py"
    f.write_text("print('hi')\n")

    # Read off the call, not inferred from wall time: spawn and initialize sit inside the check too.
    from agent.lsp.client import LSPClient
    budgets = []
    real_wait = LSPClient.wait_for_diagnostics

    async def recording_wait(self, path, version, *, mode="document", timeout=None):
        budgets.append(timeout)
        return await real_wait(self, path, version, mode=mode, timeout=timeout)

    monkeypatch.setattr(LSPClient, "wait_for_diagnostics", recording_wait)

    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
    )
    try:
        start = time.monotonic()
        result = check_edit(svc, f)
        elapsed = time.monotonic() - start

        assert elapsed >= 1.5, f"check returned before the wait budget: {elapsed:.2f}s"
        assert budgets and all(b == pytest.approx(2.0) for b in budgets), (
            f"check must wait with wait_timeout=2.0, not the 5s fallback: {budgets}"
        )
        assert svc.get_status()["broken"] == []
        assert result is not None and result.diagnostics is None  # no verdict, never stale data
    finally:
        svc.shutdown()


def test_service_e2e_delta_filter(mock_pyright):
    """An error already present before the edit is not reported as introduced by it."""
    repo = mock_pyright
    f = repo / "x.py"
    f.write_text("print('hi')\n")

    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=3.0,
        install_strategy="manual",
    )
    try:
        assert svc.resolve_server(str(f)).runnable
        # The mock reports one error for any content, so the pre-edit verdict holds the same error.
        result = check_edit(svc, f, pre_text="print('hi')\n")
        assert result.diagnostics == []
    finally:
        svc.shutdown()


@pytest.mark.parametrize("failed_script", ["clean_eof", "malformed_frame"])
def test_service_replaces_client_after_reader_failure(
    tmp_path, monkeypatch, failed_script
):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "pyproject.toml").write_text("")
    source = repo / "x.py"
    source.write_text("print('hi')\n")
    monkeypatch.chdir(str(repo))
    server = _install_mock_server(
        monkeypatch, [failed_script, "clean"], "pyright"
    )
    spawn_count = next(server)

    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=0.5,
        install_strategy="manual",
    )
    try:
        async def _break_first_client():
            client = await svc._get_or_spawn(str(source))
            assert client is not None
            reader_task = client._reader_task
            assert reader_task is not None
            await client.open_file(str(source), language_id="python")
            await asyncio.wait_for(asyncio.shield(reader_task), timeout=3.0)
            return client

        first = svc._loop.run(_break_first_client(), timeout=5.0)
        replacement = svc._loop.run(svc._get_or_spawn(str(source)), timeout=5.0)

        assert not first.is_running
        assert replacement is not None
        assert replacement is not first
        assert replacement.is_running
        assert spawn_count["value"] == 2
    finally:
        svc.shutdown()
        try:
            next(server)
        except StopIteration:
            pass


def test_reused_client_refreshes_last_used_and_survives_reap(mock_pyright):
    """A client re-acquired from the cache must have its ``_last_used``
    timestamp refreshed so a subsequent sweep does NOT evict it.

    Covers the timestamp refresh on the existing-client fast path in
    ``_get_or_spawn`` — without it, a client in constant use would be
    reaped ``idle_timeout`` seconds after its FIRST use.
    """
    repo = mock_pyright
    f = repo / "x.py"
    f.write_text("")
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=3.0,
        install_strategy="manual",
        idle_timeout=60.0,  # sweeps manually below; loop never fires
    )
    try:
        check_edit(svc, f)
        key = next(iter(svc._clients))
        first_used = svc._last_used[key]

        # Age the timestamp past the cutoff, then re-acquire the client.
        svc._last_used[key] = first_used - 120.0
        check_edit(svc, f)
        assert svc._last_used[key] > first_used - 120.0, (
            "re-acquiring a cached client must refresh _last_used"
        )

        # A sweep right after reuse must keep the client.
        svc._loop.run(svc._reap_idle_once(), timeout=5.0)
        assert key in svc._clients
        assert svc.get_status()["clients"]
    finally:
        svc.shutdown()


def test_reaper_survives_sweep_error(mock_pyright):
    """One failing sweep must not kill the reaper loop — the loop's
    ``except Exception`` guard must swallow the error and keep sweeping."""
    repo = mock_pyright
    f = repo / "x.py"
    f.write_text("")
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=3.0,
        install_strategy="manual",
        idle_timeout=0.1,
    )
    try:
        # Sabotage the sweep itself so the reaper-loop except branch
        # actually runs (a failing client.shutdown() would be swallowed
        # by gather(return_exceptions=True) and never reach the loop).
        calls = {"n": 0}
        real_reap = svc._reap_idle_once

        async def _flaky_reap():
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("sweep sabotage")
            await real_reap()

        svc._reap_idle_once = _flaky_reap  # type: ignore[method-assign]

        check_edit(svc, f)
        assert svc.get_status()["clients"]

        # First sweep raises; later sweeps must still reap the client.
        wait_until(lambda: not svc.get_status()["clients"], timeout=5.0, what="idle client reaped")

        assert calls["n"] >= 2, "reaper loop died after the failing sweep"
        assert svc.get_status()["clients"] == []
        assert svc._idle_reaper_task is not None
        assert not svc._idle_reaper_task.done()
    finally:
        svc.shutdown()
