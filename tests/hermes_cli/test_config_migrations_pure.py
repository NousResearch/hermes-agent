"""Tests for pure doc-to-doc migrations, declarative effects, and cross-process locking (#151791 Step 8)."""

from __future__ import annotations

from contextlib import contextmanager
import copy
import os
import threading

import hermes_yaml as yaml
import pytest

from hermes_cli import config as cfg
from hermes_cli.config_migrations import (
    MIGRATIONS,
    BoundMigrationEffect,
    ClearEnv,
    ConfigMigrationPlan,
    MakeDir,
    MigrationInputs,
    PrintNotice,
    RemoveEnvIfEquals,
    StripSoulProtocol,
    apply_migration_effect,
    compute_migration_stamp,
    finish_migration_effects,
    migration_due_for_doc,
    plan_migrations,
    run_migrations,
)


def test_plan_migrations_is_pure_and_isolated_from_active_home(tmp_path, monkeypatch, capsys):
    """plan_migrations() never mutates input, never reads/writes the active home, and emits plain Effect data."""
    home = tmp_path / "live-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / ".env").write_text("AGENT_BROWSER_HEADED=true\n", encoding="utf-8")

    raw = {
        "_config_version": 12,
        "terminal": {"vercel_runtime": "node24"},
        "security": {"tirith_enabled": True},
        "prompt_caching": {"cache_ttl": "5m"},
    }
    snapshot = copy.deepcopy(raw)
    plan = plan_migrations(raw, 12, quiet=False)

    assert isinstance(plan, ConfigMigrationPlan) and raw == snapshot and capsys.readouterr().out == ""
    assert not (home / "logs" / "curator").exists() and plan.failed_step is None
    assert "headed" not in (plan.document.get("browser") or {})
    assert plan.document["prompt_caching"]["cache_ttl"] == "5m"
    assert not any(isinstance(e, BoundMigrationEffect) for e in plan.effects)
    assert any(isinstance(e, ClearEnv) and e.names == ("LLM_MODEL", "OPENAI_MODEL") for e in plan.effects)
    assert any(isinstance(e, MakeDir) and e.parts == ("logs", "curator") for e in plan.effects)
    assert any(isinstance(e, StripSoulProtocol) for e in plan.effects)
    assert any(isinstance(e, RemoveEnvIfEquals) and e.name == "TERMINAL_VERCEL_RUNTIME" for e in plan.effects)
    assert any(isinstance(e, PrintNotice) for e in plan.effects)
    assert plan.stamp_to == MIGRATIONS[-1][0] and plan.doc_changed and plan.needs_write
    assert "tirith_enabled" not in (plan.document.get("security") or {})


def test_plan_migrations_inputs_target_ver_config_only_and_refusals(tmp_path, monkeypatch):
    """Explicit MigrationInputs drive v52/v54 purely; target_ver caps steps; config_only & refusals match live."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "nonexistent-home"))
    latest = MIGRATIONS[-1][0]

    seeded_yaml = 'prompt_caching:\n  cache_ttl: "5m"  # use "1h" for long sessions with pauses between turns\n'
    plan = plan_migrations(
        {"_config_version": 51, "prompt_caching": {"cache_ttl": "5m"}}, 51,
        inputs=MigrationInputs(raw_config_text=seeded_yaml, agent_browser_env={"AGENT_BROWSER_HEADED": "true"}),
    )
    assert plan.document["browser"]["headed"] is True
    assert "cache_ttl" not in (plan.document.get("prompt_caching") or {})

    capped = plan_migrations({"_config_version": 57, "voice": {"gpt_live": {"model": "gpt-realtime"}}}, 57, target_ver=58)
    assert capped.stamp_to == 58 and capped.document["voice"]["gpt_live"]["model"] == "gpt-realtime"

    cfg_only = plan_migrations({"_config_version": 12, "security": {"tirith_enabled": True}}, 12, config_only=True)
    assert not any(isinstance(e, (ClearEnv, MakeDir, StripSoulProtocol, RemoveEnvIfEquals)) for e in cfg_only.effects)
    assert "tirith_enabled" not in (cfg_only.document.get("security") or {})

    for ver in (latest + 3, 5):
        refused = plan_migrations({"_config_version": ver, "security": {"tirith_enabled": True}}, ver)
        assert refused.refused_reason and refused.stamp_to is None and not refused.doc_changed and not refused.needs_write

    bump = plan_migrations({"_config_version": latest - 1, "voice": {"voice_chat_mode": "chained"}}, latest - 1)
    assert not bump.doc_changed and bump.stamp_to == latest and bump.needs_write


def test_migrates_empty_legacy_plugins_disabled_mapping_to_list():
    current = MIGRATIONS[-1][0] - 1
    raw = {"_config_version": current, "plugins": {"disabled": {}}}

    plan = plan_migrations(raw, current, quiet=True)

    assert plan.document["plugins"]["disabled"] == []
    assert plan.stamp_to == MIGRATIONS[-1][0]
    assert plan.doc_changed and plan.needs_write


def test_stamp_independent_migration_repairs_empty_legacy_mapping_at_latest_version():
    latest = MIGRATIONS[-1][0]
    raw = {"_config_version": latest, "plugins": {"disabled": {}}}

    plan = plan_migrations(raw, latest, target_ver=latest, quiet=True)

    assert plan.document["plugins"]["disabled"] == []
    assert plan.stamp_to == latest and plan.doc_changed and plan.needs_write


def test_unversioned_migration_repairs_empty_legacy_mapping():
    latest = MIGRATIONS[-1][0]
    raw = {"plugins": {"disabled": {}}}

    plan = plan_migrations(raw, 0, target_ver=latest, unversioned=True, quiet=True)

    assert plan.document["plugins"]["disabled"] == []
    assert plan.stamp_to == latest and plan.doc_changed and plan.needs_write


def test_compute_migration_stamp_and_migration_due_for_doc():
    latest = MIGRATIONS[-1][0]
    assert compute_migration_stamp(12, latest, has_explicit_version=True, failed_step=None) == latest
    assert compute_migration_stamp(12, latest, has_explicit_version=True, failed_step=30) == 29
    assert compute_migration_stamp(29, latest, has_explicit_version=True, failed_step=25) == 29
    assert compute_migration_stamp(0, latest, has_explicit_version=False, failed_step=30) is None
    assert compute_migration_stamp(0, latest, has_explicit_version=False, failed_step=None) == latest
    assert migration_due_for_doc({"_config_version": latest}, latest, latest) is False
    assert migration_due_for_doc({"_config_version": latest + 5}, latest + 5, latest) is False
    assert migration_due_for_doc({"_config_version": latest - 1}, latest - 1, latest) is True
    assert migration_due_for_doc({"_config_version": latest, "security": {"tirith_enabled": True}}, latest, latest) is True


def test_legacy_run_migrations_binding_and_apply_effects(tmp_path, monkeypatch, capsys):
    """Legacy `for e in effects: e()` keeps results binding; finish_migration_effects runs typed & callable."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "SOUL.md").write_text("# Me\n\n## Messaging other agents\nold\n", encoding="utf-8")

    legacy_results: dict[str, list[str]] = {"env_added": [], "config_added": [], "warnings": []}
    legacy_effects: list = []
    run_migrations(40, legacy_results, quiet=True, config={"voice": {"voice_chat_mode": "chained"}}, effects=legacy_effects)
    for eff in legacy_effects:
        eff()
    assert any("SOUL.md" in item for item in legacy_results["config_added"])

    (home / ".env").write_text("LLM_MODEL=old-model\nTERMINAL_VERCEL_RUNTIME=node24\nKEEP_ME=ok\n", encoding="utf-8")
    called: list[str] = []
    results: dict[str, list[str]] = {"env_added": [], "config_added": [], "warnings": []}
    finish_migration_effects([
        PrintNotice("  ✓ step notice"),
        MakeDir(parts=("logs", "curator")),
        ClearEnv(names=("LLM_MODEL",), notice_template="  ✓ cleared {name}", quiet=False),
        RemoveEnvIfEquals("TERMINAL_VERCEL_RUNTIME", "node24", "  ✓ removed vercel runtime", quiet=False),
        lambda: called.append("legacy"),
    ], results)

    assert (home / "logs" / "curator").is_dir() and called == ["legacy"]
    out = capsys.readouterr().out
    assert "step notice" in out and "cleared LLM_MODEL" in out and "removed vercel runtime" in out
    env_text = (home / ".env").read_text(encoding="utf-8")
    assert "KEEP_ME=ok" in env_text and "LLM_MODEL=old-model" not in env_text and "TERMINAL_VERCEL_RUNTIME=node24" not in env_text
    apply_migration_effect(PrintNotice("direct"), results)
    assert "direct" in capsys.readouterr().out


def test_migrate_config_serializes_with_path_write_lock_and_skips_missing_config(tmp_path, monkeypatch):
    empty_home = tmp_path / "empty-home"
    empty_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(empty_home))
    cfg.migrate_config(interactive=False, quiet=True)
    assert not (empty_home / "config.yaml.lock").exists()

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    config_path = home / "config.yaml"
    latest = MIGRATIONS[-1][0]
    config_path.write_text(f"_config_version: {latest - 1}\n", encoding="utf-8")

    entered, waiting, release = threading.Event(), threading.Event(), threading.Event()
    save_calls, real_save, real_lock = [], cfg.save_config, cfg._path_write_lock
    monkeypatch.setattr(cfg, "save_config", lambda *a, **kw: (save_calls.append(a), real_save(*a, **kw))[1])

    def holder():
        with real_lock(config_path, "config"):
            entered.set()
            assert waiting.wait(timeout=5.0)
            config_path.write_text(f"_config_version: {latest}\ndisplay:\n  skin: noir\n", encoding="utf-8")
            release.set()

    t = threading.Thread(target=holder)
    t.start()
    assert entered.wait(timeout=5.0)
    monkeypatch.setattr(cfg, "_path_write_lock", lambda p, label="environment": (waiting.set() if label == "config" else None, real_lock(p, label))[1])
    try:
        cfg.migrate_config(interactive=False, quiet=True)
    finally:
        waiting.set()
        t.join(timeout=5.0)
    assert release.is_set() and save_calls == []
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert data["_config_version"] == latest and data["display"]["skin"] == "noir"


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores directory modes")
@pytest.mark.parametrize("quiet", [True, False])
def test_readonly_home_with_effects_acquires_config_lock_before_commit_read(tmp_path, monkeypatch, quiet):
    home = tmp_path / "ro-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("_config_version: 30\n", encoding="utf-8")
    (home / ".env").write_text("TERMINAL_VERCEL_RUNTIME=node24\n", encoding="utf-8")

    depth, depths, real_lock, real_read = [0], [], cfg._path_write_lock, cfg.read_raw_config

    @contextmanager
    def spy_lock(target_path, label="environment"):
        with real_lock(target_path, label):
            if label == "config":
                depth[0] += 1
            try:
                yield
            finally:
                if label == "config":
                    depth[0] -= 1

    monkeypatch.setattr(cfg, "_path_write_lock", spy_lock)
    monkeypatch.setattr(cfg, "read_raw_config", lambda: (depths.append(depth[0]), real_read())[1])
    os.chmod(home, 0o555)
    try:
        cfg.migrate_config(interactive=False, quiet=quiet)
    finally:
        os.chmod(home, 0o755)
    assert depths[-1] >= 1 and "TERMINAL_VERCEL_RUNTIME=node24" not in (home / ".env").read_text(encoding="utf-8")


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores directory modes")
def test_readonly_home_with_print_notice_only_stays_fail_closed(tmp_path, monkeypatch):
    home = tmp_path / "ro-notice-only"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(f"_config_version: {MIGRATIONS[-1][0]}\nsecurity:\n  tirith_enabled: true\n", encoding="utf-8")
    os.chmod(home, 0o555)
    try:
        with pytest.raises(PermissionError):
            cfg.migrate_config(interactive=False, quiet=False)
    finally:
        os.chmod(home, 0o755)
