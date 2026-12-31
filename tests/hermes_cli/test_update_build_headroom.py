"""Tests for deferring pre-build POSIX gateway resume on memory-constrained hosts (#180585)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from hermes_cli import update_build_headroom as headroom


def _write_meminfo(path: Path, *, total_mb: int, available_mb: int | None = None) -> Path:
    lines = [f"MemTotal:       {total_mb * 1024} kB"]
    if available_mb is not None:
        lines.append(f"MemAvailable:   {available_mb * 1024} kB")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_cgroup_v2(
    tmp_path: Path,
    *,
    rel: str = "user.slice/app.slice",
    max_mb: int | str = "max",
    high_mb: int | str = "max",
    current_mb: int = 0,
) -> tuple[Path, Path]:
    cg_root = tmp_path / "cgroup"
    leaf = cg_root / rel
    leaf.mkdir(parents=True)
    (cg_root / "memory.max").write_text("max\n", encoding="utf-8")
    (cg_root / "memory.high").write_text("max\n", encoding="utf-8")
    max_val = "max" if max_mb == "max" else str(int(max_mb) * 1024 * 1024)
    high_val = "max" if high_mb == "max" else str(int(high_mb) * 1024 * 1024)
    (leaf / "memory.max").write_text(f"{max_val}\n", encoding="utf-8")
    (leaf / "memory.high").write_text(f"{high_val}\n", encoding="utf-8")
    (leaf / "memory.current").write_text(f"{current_mb * 1024 * 1024}\n", encoding="utf-8")
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text(f"0::/{rel}\n", encoding="utf-8")
    return cg_root, proc_cg


class TestConcurrentBuildHeadroom:
    def test_8gb_bare_metal_host_with_4gb_available_defers(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HERMES_WEB_BUILD_LIGHT", raising=False)
        cg_root, proc_cg = _write_cgroup_v2(tmp_path, max_mb="max")
        meminfo = _write_meminfo(tmp_path / "meminfo", total_mb=7648, available_mb=4100)

        assert headroom.has_concurrent_build_headroom(
            cgroup_root=cg_root, proc_cgroup=proc_cg, meminfo=meminfo,
        ) is False

    def test_16gb_host_with_ample_available_ram_allows_early_resume(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HERMES_WEB_BUILD_LIGHT", raising=False)
        cg_root, proc_cg = _write_cgroup_v2(tmp_path, max_mb="max")
        meminfo = _write_meminfo(tmp_path / "meminfo", total_mb=15800, available_mb=9200)

        assert headroom.has_concurrent_build_headroom(
            cgroup_root=cg_root, proc_cgroup=proc_cg, meminfo=meminfo,
        ) is True

    def test_cgroup_memory_limit_overrides_ample_host_ram(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HERMES_WEB_BUILD_LIGHT", raising=False)
        cg_root, proc_cg = _write_cgroup_v2(
            tmp_path, max_mb=4096, current_mb=512,
        )
        meminfo = _write_meminfo(tmp_path / "meminfo", total_mb=32768, available_mb=24000)

        assert headroom.has_concurrent_build_headroom(
            cgroup_root=cg_root, proc_cgroup=proc_cg, meminfo=meminfo,
        ) is False

    def test_light_build_flag_always_defers_concurrent_gateway_resume(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_WEB_BUILD_LIGHT", "1")
        cg_root, proc_cg = _write_cgroup_v2(tmp_path, max_mb="max")
        meminfo = _write_meminfo(tmp_path / "meminfo", total_mb=32768, available_mb=24000)

        assert headroom.has_concurrent_build_headroom(
            cgroup_root=cg_root, proc_cgroup=proc_cg, meminfo=meminfo,
        ) is False

    def test_sysconf_fallback_when_proc_meminfo_absent(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HERMES_WEB_BUILD_LIGHT", raising=False)
        missing_cg = tmp_path / "no-cgroup"
        missing_proc = tmp_path / "no-proc-cgroup"
        missing_meminfo = tmp_path / "no-meminfo"

        monkeypatch.setattr(headroom, "_sysconf_total_mb", lambda: 8192)
        assert headroom.has_concurrent_build_headroom(
            cgroup_root=missing_cg, proc_cgroup=missing_proc, meminfo=missing_meminfo,
        ) is False

        monkeypatch.setattr(headroom, "_sysconf_total_mb", lambda: 16384)
        assert headroom.has_concurrent_build_headroom(
            cgroup_root=missing_cg, proc_cgroup=missing_proc, meminfo=missing_meminfo,
        ) is True


class TestFrontendBuildPendingAndDeferral:
    def test_up_to_date_frontends_do_not_defer_even_on_small_host(self, tmp_path, monkeypatch):
        from hermes_cli import source_build

        (tmp_path / "ui-tui").mkdir()
        (tmp_path / "ui-tui/package.json").write_text("{}", encoding="utf-8")
        (tmp_path / "web").mkdir()
        (tmp_path / "web/package.json").write_text("{}", encoding="utf-8")

        monkeypatch.setattr(source_build, "source_product_current", lambda *_a: True)
        monkeypatch.setattr(headroom, "has_concurrent_build_headroom", lambda: False)

        request = {
            "source": str(tmp_path),
            "desktop": False,
            "windows_resume": {"resume_needed": True, "platform": "posix"},
        }
        assert headroom.should_defer_pre_build_gateway_resume(request) is False

    def test_stale_served_webapp_defers_on_low_memory_host(self, tmp_path, monkeypatch):
        from gateway import webapp_listener
        from hermes_cli import source_build, steward, webapp
        from pm import plugins_state

        scripts_dir = tmp_path / "apps/desktop/scripts"
        scripts_dir.mkdir(parents=True)
        (scripts_dir / "build-webapp.mjs").write_text("// stub\n", encoding="utf-8")

        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(plugins_state, "dependency_homes", lambda: [home])
        monkeypatch.setattr(webapp_listener, "webapp_settings", lambda _h: SimpleNamespace(enabled=True))
        monkeypatch.setattr(webapp, "packaged_webapp_dist", lambda: None)
        monkeypatch.setattr(steward, "is_bundled_payload", lambda _r: False)
        monkeypatch.setattr(webapp, "webapp_bundle_stale", lambda _d: False)
        monkeypatch.setattr(source_build, "source_product_current", lambda _r, product, _o: product != "webapp")
        monkeypatch.setattr(headroom, "has_concurrent_build_headroom", lambda: False)

        request = {
            "source": str(tmp_path),
            "desktop": False,
            "windows_resume": {"resume_needed": True, "platform": "posix"},
        }
        assert headroom.should_defer_pre_build_gateway_resume(request) is True

    def test_disabled_webapp_with_current_web_and_tui_does_not_defer(self, tmp_path, monkeypatch):
        from gateway import webapp_listener
        from hermes_cli import source_build
        from pm import plugins_state

        for rel in ("ui-tui", "web", "apps/desktop/scripts"):
            (tmp_path / rel).mkdir(parents=True)
        (tmp_path / "ui-tui/package.json").write_text("{}", encoding="utf-8")
        (tmp_path / "web/package.json").write_text("{}", encoding="utf-8")
        (tmp_path / "apps/desktop/scripts/build-webapp.mjs").write_text("// stub\n", encoding="utf-8")

        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(plugins_state, "dependency_homes", lambda: [home])
        monkeypatch.setattr(webapp_listener, "webapp_settings", lambda _h: SimpleNamespace(enabled=False))
        monkeypatch.setattr(source_build, "source_product_current", lambda *_a: True)
        monkeypatch.setattr(headroom, "has_concurrent_build_headroom", lambda: False)

        request = {
            "source": str(tmp_path),
            "desktop": False,
            "windows_resume": {"resume_needed": True, "platform": "posix"},
        }
        assert headroom.should_defer_pre_build_gateway_resume(request) is False


class TestUpdateCompletionIntegration:
    def test_resume_paused_before_build_defers_then_resumes_when_not_before_build(
        self, tmp_path, monkeypatch, capsys
    ):
        from hermes_cli import default_plugins, update_cmd, update_cmd_maint, update_completion

        calls: list[str] = []
        monkeypatch.setattr(headroom, "should_defer_pre_build_gateway_resume", lambda _req: True)
        monkeypatch.setattr(
            update_cmd_maint, "_invalidate_live_plugin_catalog_caches", lambda: calls.append("invalidate")
        )
        monkeypatch.setattr(default_plugins, "install_and_record", lambda: calls.append("plugins"))
        monkeypatch.setattr(
            update_cmd._m(), "_resume_windows_gateways_after_update", lambda _t: calls.append("resume")
        )

        token = {"resume_needed": True, "platform": "posix"}
        request = {"source": str(tmp_path), "windows_resume": token}

        update_completion._resume_paused_before_build(request, before_build=True)
        assert calls == []
        assert token["resume_needed"] is True
        assert "Deferring paused gateway restart" in capsys.readouterr().out

        # Fallback path when the build step did not run (before_build=False) still resumes.
        update_completion._resume_paused_before_build(request, before_build=False)
        assert calls == ["invalidate", "plugins", "resume"]

    def test_deferred_posix_resume_is_not_skipped_by_post_build_fleet_skip_guard(
        self, tmp_path, monkeypatch
    ):
        from hermes_cli import (
            source_completion,
            update_cmd,
            update_cmd_posix_pause,
            update_completion,
            update_receipt,
        )

        events: list[str] = []
        token = {"resume_needed": True, "platform": "posix"}
        request = {
            "source": str(tmp_path),
            "home": str(tmp_path / "home"),
            "branch": "main",
            "desktop": False,
            "assume_yes": True,
            "gateway_mode": True,
            "no_gateway_restart": False,
            "pre_update_version": "1.0.6",
            "snapshot_id": None,
            "sibling_snapshots": {},
            "plan": {"runtimes": []},
            "windows_resume": token,
        }

        def fake_complete(root, **kwargs):
            kwargs["after_dependencies"]()
            events.append("built")
            return True

        monkeypatch.setattr(headroom, "should_defer_pre_build_gateway_resume", lambda _req: True)
        monkeypatch.setattr(update_completion, "_record_owed_user_action", lambda _req: True)
        monkeypatch.setattr(update_cmd, "_sweep_bytecode_after_update", lambda _b: None)
        monkeypatch.setattr("hermes_cli.update_launch_files.refresh_launch_files", lambda: events.append("launch_files"))
        monkeypatch.setattr(source_completion, "complete_source_checkout", fake_complete)
        monkeypatch.setattr(update_receipt, "record_build_stage", lambda _f: None)
        monkeypatch.setattr(update_receipt, "record_stage", lambda *_a: None)
        monkeypatch.setattr(update_receipt, "record_skip", lambda *_a: events.append("skipped"))
        monkeypatch.setattr("hermes_cli.venv_sync.clear_completion", lambda _r: None)
        monkeypatch.setattr(update_cmd, "_write_gateway_update_exit_code", lambda _ok: events.append("exit_code"))
        monkeypatch.setattr(update_cmd, "_fleet_restart_skip_reason", lambda _plan: "already restarted")
        monkeypatch.setattr(update_cmd, "_pending_fleet_restart_needed", lambda: False)
        monkeypatch.setattr(update_cmd_posix_pause, "adopt_left_pending", lambda _t: None)
        monkeypatch.setattr(update_cmd_posix_pause, "adopt_kept_live_isolated", lambda _t: None)
        monkeypatch.setattr(update_cmd, "_restart_gateway_fleet_after_update", lambda *_a: SimpleNamespace(incomplete=False))

        def fake_merge(_out, resume_token, _gw_mode):
            resume_token["resume_needed"] = False
            events.append("post_build_resume")

        monkeypatch.setattr(update_cmd, "_resume_windows_gateways_and_merge_outcome", fake_merge)
        monkeypatch.setattr(update_cmd, "_verify_fleet_after_update", lambda *_a, **_k: events.append("verified"))

        assert update_completion._complete_selected(request) is True
        assert token["resume_needed"] is False
        assert events == ["launch_files", "built", "exit_code", "post_build_resume", "verified"]

