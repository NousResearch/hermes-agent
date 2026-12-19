"""Tests for host-bound worker memory sizing in ``gateway.systemd_scope``."""

from __future__ import annotations

from gateway import systemd_scope


def _mock_host_memory(monkeypatch, *, cgroup_limit: str, phys_pages: int = 4 * 1024 * 1024) -> None:
    monkeypatch.setattr(
        systemd_scope.Path,
        "read_text",
        lambda self, **_kwargs: (
            "0::/worker.slice" if str(self) == "/proc/self/cgroup" else cgroup_limit
        ),
    )
    monkeypatch.setattr(
        systemd_scope.os,
        "sysconf",
        lambda name: {"SC_PHYS_PAGES": phys_pages, "SC_PAGE_SIZE": 4096}[name],
    )


def test_worker_memory_limit_scales_beyond_four_gib_on_large_host(monkeypatch):
    monkeypatch.delenv("TERMINAL_LOCAL_MEMORY_MAX_MB", raising=False)
    _mock_host_memory(monkeypatch, cgroup_limit="max")

    assert systemd_scope._worker_memory_max_bytes() == 8 * 1024 * 1024 * 1024


def test_worker_memory_limit_honors_enclosing_cgroup(monkeypatch):
    monkeypatch.delenv("TERMINAL_LOCAL_MEMORY_MAX_MB", raising=False)
    _mock_host_memory(monkeypatch, cgroup_limit=str(6 * 1024 * 1024 * 1024))

    assert systemd_scope._worker_memory_max_bytes() == 6 * 1024 * 1024 * 1024


def test_worker_memory_limit_honors_explicit_lower_override(monkeypatch):
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "1024")
    _mock_host_memory(monkeypatch, cgroup_limit=str(6 * 1024 * 1024 * 1024))

    assert systemd_scope._worker_memory_max_bytes() == 1024 * 1024 * 1024


def test_worker_memory_limit_falls_back_when_no_resource_signals(monkeypatch):
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "999999")
    monkeypatch.setattr(
        systemd_scope.Path,
        "read_text",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("no cgroup")),
    )
    monkeypatch.setattr(
        systemd_scope.os,
        "sysconf",
        lambda *_args: (_ for _ in ()).throw(OSError("no sysconf")),
    )

    assert systemd_scope._worker_memory_max_bytes() == systemd_scope._DEFAULT_WORKER_MEMORY_MAX_BYTES
