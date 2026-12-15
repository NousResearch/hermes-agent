"""Per-worker systemd scope ``MemoryMax`` bound (gateway/systemd_scope.py)."""

import pytest

from gateway import systemd_scope as scope

_GIB = 1024 * 1024 * 1024


def _host(monkeypatch, *, ram_gib, cgroup_gib=None):
    """Pin the host facts: physical RAM and the gateway's enclosing memory.max."""
    monkeypatch.delenv("TERMINAL_LOCAL_MEMORY_MAX_MB", raising=False)
    pages = ram_gib * _GIB // 4096
    monkeypatch.setattr(
        scope.os,
        "sysconf",
        lambda name: pages if name == "SC_PHYS_PAGES" else 4096,
        raising=False,
    )
    monkeypatch.setattr(
        scope,
        "_enclosing_cgroup_memory_max_bytes",
        lambda: None if cgroup_gib is None else cgroup_gib * _GIB,
    )


def _write_config(body: str) -> None:
    from hermes_cli.config import get_config_path

    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def test_worker_memory_limit_honors_local_guard_mb_override(monkeypatch):
    _host(monkeypatch, ram_gib=128)
    _write_config("terminal:\n  worker_memory_max_mb: auto\n")
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "123")
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/systemd-run")

    argv = scope._build_systemd_scope_argv(
        ["/bin/bash", "-lc", "true"],
        unit_suffix="test",
    )

    assert f"MemoryMax={123 * 1024 * 1024}" in argv


def test_worker_memory_limit_caps_oversized_local_guard_override(monkeypatch):
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "999999")
    monkeypatch.setattr(
        scope.Path,
        "read_text",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("no cgroup")),
    )
    monkeypatch.setattr(
        scope.os,
        "sysconf",
        lambda *_args: (_ for _ in ()).throw(OSError("no sysconf")),
        raising=False,
    )

    assert scope._worker_memory_max_bytes() == scope._DEFAULT_WORKER_MEMORY_MAX_BYTES


def test_worker_memory_limit_auto_keeps_4gib_cap_on_large_host(monkeypatch):
    _host(monkeypatch, ram_gib=128)
    _write_config("terminal:\n  worker_memory_max_mb: auto\n")

    assert scope._worker_memory_max_bytes() == scope._WORKER_MEMORY_MAX_CAP_BYTES


@pytest.mark.parametrize("value", ["8192", "'8192'"])
def test_worker_memory_limit_explicit_config_raises_auto_cap(monkeypatch, value):
    """A config.yaml value (YAML int or the quoted string `hermes config set`
    writes) lifts the scope past the 4 GiB auto cap, and reaches the real argv."""
    _host(monkeypatch, ram_gib=128)
    _write_config(f"terminal:\n  worker_memory_max_mb: {value}\n")
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/systemd-run")

    argv = scope._build_systemd_scope_argv(["/bin/bash", "-lc", "true"], unit_suffix="t")

    assert f"MemoryMax={8 * _GIB}" in argv


def test_worker_memory_limit_explicit_config_is_clamped_by_enclosing_cgroup(monkeypatch):
    _host(monkeypatch, ram_gib=128, cgroup_gib=6)
    _write_config("terminal:\n  worker_memory_max_mb: 8192\n")

    assert scope._worker_memory_max_bytes() == 6 * _GIB


def test_worker_memory_limit_explicit_config_is_clamped_by_physical_ram(monkeypatch):
    _host(monkeypatch, ram_gib=4)
    _write_config("terminal:\n  worker_memory_max_mb: 999999\n")

    assert scope._worker_memory_max_bytes() == 4 * _GIB


def test_worker_memory_limit_local_guard_still_only_tightens_explicit_config(monkeypatch):
    _host(monkeypatch, ram_gib=128)
    _write_config("terminal:\n  worker_memory_max_mb: 8192\n")

    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "2048")
    assert scope._worker_memory_max_bytes() == 2 * _GIB
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "16384")
    assert scope._worker_memory_max_bytes() == 8 * _GIB


@pytest.mark.parametrize(
    "value", ["invalid", "0", "63", "true", "8192.5", "'8192.5'", "[8192]", "-1"]
)
def test_worker_memory_limit_invalid_config_falls_back_to_auto_bound(monkeypatch, value):
    """Fractional, boolean, sub-floor or non-scalar values never widen the cap."""
    _host(monkeypatch, ram_gib=128)
    _write_config(f"terminal:\n  worker_memory_max_mb: {value}\n")

    assert scope._worker_memory_max_bytes() == scope._WORKER_MEMORY_MAX_CAP_BYTES


def test_worker_memory_limit_reads_managed_overlay_and_env_refs(monkeypatch, tmp_path):
    """An administrator's managed value beats the user's, and ``${VAR}`` expands."""
    _host(monkeypatch, ram_gib=128)
    monkeypatch.setenv("WORKER_MB", "8192")
    _write_config("terminal:\n  worker_memory_max_mb: ${WORKER_MB}\n")
    assert scope._worker_memory_max_bytes() == 8 * _GIB

    (tmp_path / "config.yaml").write_text("terminal:\n  worker_memory_max_mb: 2048\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path))
    assert scope._worker_memory_max_bytes() == 2 * _GIB


def test_worker_memory_limit_warnings_never_echo_config_contents(monkeypatch, caplog):
    """An invalid value or an unreadable config is reported without its contents."""
    import logging

    secret = "synthetic_secret_mem_7c41ab"
    _host(monkeypatch, ram_gib=128)
    _write_config(f"terminal:\n  worker_memory_max_mb: sk-{secret}\n")
    with caplog.at_level(logging.WARNING, logger="gateway.systemd_scope"):
        assert scope._worker_memory_max_bytes() == scope._WORKER_MEMORY_MAX_CAP_BYTES

    def _unreadable(*_args, **_kwargs):
        raise ValueError(f"while parsing config.yaml line: api_key: {secret}")

    monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective", _unreadable)
    with caplog.at_level(logging.WARNING, logger="gateway.systemd_scope"):
        assert scope._worker_memory_max_bytes() == scope._WORKER_MEMORY_MAX_CAP_BYTES

    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", f"Bearer {secret}")
    with caplog.at_level(logging.WARNING, logger="gateway.systemd_scope"):
        assert scope._worker_memory_max_bytes() == scope._WORKER_MEMORY_MAX_CAP_BYTES

    text = "\n".join(logging.Formatter().format(r) for r in caplog.records)
    assert "Ignoring invalid terminal.worker_memory_max_mb" in text
    assert "Could not read terminal.worker_memory_max_mb" in text
    assert "Ignoring invalid TERMINAL_LOCAL_MEMORY_MAX_MB" in text
    assert secret not in text
