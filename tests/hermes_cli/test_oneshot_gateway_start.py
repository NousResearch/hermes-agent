"""One-shot client starts: a finite run's own gateway serves sessions only, and the gateway resolves its
code identity off the boot's critical path."""

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_client, gateway_runtime, version_info


async def _dial_kwargs(monkeypatch, **kwargs) -> dict:
    """The keywords ``connect_gateway`` ensures the owner with (the owner then refuses, ending the dial)."""
    seen = {}

    def ensure(home, **kw):
        seen.update(kw)
        return gateway_runtime.GatewayDiscovery("absent", reason_code="probe")

    monkeypatch.setattr(gateway_runtime, "run_elsewhere_verdict", lambda home: None)
    monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime", ensure)
    with pytest.raises(gateway_client.GatewayUnavailableError):
        async with gateway_client.connect_gateway(**kwargs):
            pass
    return seen


@pytest.mark.asyncio
async def test_a_single_query_process_starts_a_sessions_only_gateway(monkeypatch):
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    assert await _dial_kwargs(monkeypatch) == {"idle_exit": True, "sessions_only": True}


@pytest.mark.asyncio
async def test_other_clients_keep_starting_the_full_gateway(monkeypatch):
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    assert await _dial_kwargs(monkeypatch) == {"idle_exit": True, "sessions_only": False}
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    assert await _dial_kwargs(monkeypatch, sessions_only=False) == {"idle_exit": True, "sessions_only": False}


def test_prefetched_version_info_is_resolved_once_and_shared(monkeypatch, tmp_path):
    """A reader arriving while the prefetch thread runs git waits for that answer instead of running
    the same git calls again."""
    monkeypatch.setattr(version_info, "_cached_version_info", None)
    monkeypatch.setattr(version_info, "_stamp_or_none", lambda: None)
    monkeypatch.setattr(version_info, "_resolve_repo_dir", lambda: Path(tmp_path))
    entered, release, calls = threading.Event(), threading.Event(), []
    answer = version_info.VersionInfo("1.2.3", "1.2.3", 0, "a" * 40, "main", "git", False, 1)

    def slow_git(repo_dir, **_kw):
        calls.append(repo_dir)
        entered.set()
        assert release.wait(10)
        return answer

    monkeypatch.setattr(version_info, "_git_version_info", slow_git)
    version_info.prefetch_version_info()
    assert entered.wait(10)
    got = []
    reader = threading.Thread(target=lambda: got.append(version_info.get_version_info()))
    reader.start()
    release.set()
    reader.join(10)
    assert got == [answer] and calls == [Path(tmp_path)]
    assert version_info.get_code_identity()["sha"] == "a" * 40 and calls == [Path(tmp_path)]
    version_info.prefetch_version_info()  # already resolved: no second thread, no second git walk
    assert calls == [Path(tmp_path)]


def test_a_failed_prefetch_leaves_the_first_reader_to_resolve(monkeypatch, tmp_path):
    monkeypatch.setattr(version_info, "_cached_version_info", None)
    monkeypatch.setattr(version_info, "_stamp_or_none", lambda: None)
    monkeypatch.setattr(version_info, "_resolve_repo_dir", lambda: Path(tmp_path))
    outcomes = iter([OSError("git vanished"), SimpleNamespace(commit="b" * 40)])

    def flaky(repo_dir, **_kw):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(version_info, "_git_version_info", flaky)
    done = threading.Event()
    real_thread = threading.Thread

    class Joined(real_thread):
        def run(self):
            try:
                super().run()
            finally:
                done.set()

    monkeypatch.setattr(threading, "Thread", Joined)
    version_info.prefetch_version_info()
    assert done.wait(10)
    assert version_info.get_version_info().commit == "b" * 40
