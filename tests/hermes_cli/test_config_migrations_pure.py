"""Tests for pure doc-to-doc migrations, declarative effects, and cross-process locking (#151791 Step 8)."""

from __future__ import annotations

from contextlib import contextmanager
import copy
import os
import threading

import hermes_yaml as yaml
import pytest

from hermes_cli import config as cfg
from hermes_cli.config_migration_effects import (
    BoundMigrationEffect,
    ClearEnv,
    ConfigMigrationPlan,
    MakeDir,
    MigrationInputs,
    PrintNotice,
    RemoveEnvIfEquals,
    StripSoulProtocol,
    apply_migration_effect,
)
from hermes_cli.config_migrations import (
    MIGRATIONS,
    RETIRED_MODEL_ENV_VARS,
    compute_migration_stamp,
    finish_migration_effects,
    migration_due_for_doc,
    plan_migrations,
    run_migrations,
)


def test_plan_migrations_is_pure_and_isolated_from_active_home(tmp_path, monkeypatch, capsys):
    """plan_migrations() never mutates input, never reads/writes the active home, and emits plain Effect data."""
    # Point HERMES_HOME at a home with NO config.yaml and with active .env browser vars —
    # plan_migrations() must NOT fail on v54 (missing config.yaml) and must NOT import the live .env in v52.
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
    assert isinstance(plan, ConfigMigrationPlan)
    assert raw == snapshot
    assert capsys.readouterr().out == ""
    assert not (home / "logs" / "curator").exists()
    assert plan.failed_step is None
    # v52 did NOT read active home's .env; v54 kept "5m" because no template comment was supplied.
    assert "headed" not in (plan.document.get("browser") or {})
    assert plan.document["prompt_caching"]["cache_ttl"] == "5m"

    # Every planned effect is plain frozen MigrationEffect data (never BoundMigrationEffect).
    assert not any(isinstance(e, BoundMigrationEffect) for e in plan.effects)
    assert any(isinstance(e, ClearEnv) and e.names == RETIRED_MODEL_ENV_VARS for e in plan.effects)
    assert any(isinstance(e, MakeDir) and e.parts == ("logs", "curator") for e in plan.effects)
    assert any(isinstance(e, StripSoulProtocol) for e in plan.effects)
    assert any(
        isinstance(e, RemoveEnvIfEquals) and e.name == "TERMINAL_VERCEL_RUNTIME" and e.value == "node24"
        for e in plan.effects
    )
    assert any(isinstance(e, PrintNotice) for e in plan.effects)
    assert plan.stamp_to == MIGRATIONS[-1][0]
    assert plan.doc_changed is True
    assert plan.needs_write is True
    assert "tirith_enabled" not in (plan.document.get("security") or {})


def test_plan_migrations_honors_explicit_inputs_target_ver_and_refusal_gates(tmp_path, monkeypatch):
    """Explicit MigrationInputs drive v52/v54 purely; target_ver caps steps; floor/newer refuse cleanly."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "nonexistent-home"))

    seeded_yaml = (
        "prompt_caching:\n"
        '  cache_ttl: "5m"  # use "1h" for long sessions with pauses between turns\n'
    )
    plan = plan_migrations(
        {"_config_version": 51, "prompt_caching": {"cache_ttl": "5m"}},
        51,
        inputs=MigrationInputs(
            raw_config_text=seeded_yaml,
            agent_browser_env={"AGENT_BROWSER_HEADED": "true"},
        ),
    )
    assert plan.document["browser"]["headed"] is True
    assert "cache_ttl" not in (plan.document.get("prompt_caching") or {})

    # target_ver caps the ladder so document and stamp_to never disagree (v57 -> v58 does NOT run v59).
    capped = plan_migrations(
        {"_config_version": 57, "voice": {"gpt_live": {"model": "gpt-realtime"}}},
        57,
        target_ver=58,
    )
    assert capped.stamp_to == 58
    assert capped.document["voice"]["gpt_live"]["model"] == "gpt-realtime"

    # Refusal gates match migrate_config: newer stamp and below-floor stamp refuse with stamp_to=None.
    latest = MIGRATIONS[-1][0]
    newer = plan_migrations(
        {"_config_version": latest + 3, "security": {"tirith_enabled": True}},
        latest + 3,
    )
    assert newer.refused_reason is not None
    assert newer.stamp_to is None
    assert newer.doc_changed is False
    assert newer.needs_write is False

    below_floor = plan_migrations(
        {"_config_version": 5, "security": {"tirith_enabled": True}},
        5,
    )
    assert below_floor.refused_reason is not None
    assert below_floor.stamp_to is None
    assert below_floor.doc_changed is False
    assert below_floor.needs_write is False

    # Stamp-only bump (v58 -> latest with no doc change): doc_changed=False, needs_write=True.
    bump = plan_migrations(
        {"_config_version": latest - 1, "voice": {"voice_chat_mode": "chained"}},
        latest - 1,
    )
    assert bump.doc_changed is False
    assert bump.stamp_to == latest
    assert bump.needs_write is True


def test_plan_migrations_config_only_emits_no_filesystem_or_env_effects(tmp_path, monkeypatch):
    """config_only=True transforms the document without queuing any local file/env effects."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "unused"))
    plan = plan_migrations(
        {"_config_version": 12, "security": {"tirith_enabled": True}},
        12,
        config_only=True,
        quiet=False,
    )
    assert not any(
        isinstance(e, (ClearEnv, MakeDir, StripSoulProtocol, RemoveEnvIfEquals))
        for e in plan.effects
    )
    assert "tirith_enabled" not in (plan.document.get("security") or {})


def test_compute_migration_stamp_and_migration_due_for_doc():
    """Stamp calculation and pure in-memory due() probing handle all version cases."""
    latest = MIGRATIONS[-1][0]
    assert compute_migration_stamp(12, latest, has_explicit_version=True, failed_step=None) == latest
    assert compute_migration_stamp(12, latest, has_explicit_version=True, failed_step=30) == 29
    assert compute_migration_stamp(29, latest, has_explicit_version=True, failed_step=25) == 29
    assert compute_migration_stamp(0, latest, has_explicit_version=False, failed_step=30) is None
    assert compute_migration_stamp(0, latest, has_explicit_version=False, failed_step=None) == latest

    assert migration_due_for_doc({"_config_version": latest}, latest, latest) is False
    assert migration_due_for_doc({"_config_version": latest + 5}, latest + 5, latest) is False
    assert migration_due_for_doc({"_config_version": latest - 1}, latest - 1, latest) is True
    assert migration_due_for_doc(
        {"_config_version": latest, "security": {"tirith_enabled": True}},
        latest,
        latest,
    ) is True


def test_legacy_run_migrations_effects_keep_results_binding_and_apply_effects(tmp_path, monkeypatch, capsys):
    """Legacy `for e in effects: e()` preserves results binding; finish_migration_effects runs typed & callable."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / ".env").write_text(
        "LLM_MODEL=old-model\nTERMINAL_VERCEL_RUNTIME=node24\nKEEP_ME=ok\n",
        encoding="utf-8",
    )

    legacy_results: dict[str, list[str]] = {"env_added": [], "config_added": [], "warnings": []}
    legacy_effects: list = []
    (home / "SOUL.md").write_text("# Me\n\n## Messaging other agents\nold\n", encoding="utf-8")
    run_migrations(
        40,
        legacy_results,
        quiet=True,
        config={"voice": {"voice_chat_mode": "chained"}},
        effects=legacy_effects,
    )
    for eff in legacy_effects:
        eff()
    assert any("SOUL.md" in item for item in legacy_results["config_added"])

    # Re-seed .env since the v40->latest run above already removed TERMINAL_VERCEL_RUNTIME=node24.
    (home / ".env").write_text(
        "LLM_MODEL=old-model\nTERMINAL_VERCEL_RUNTIME=node24\nKEEP_ME=ok\n",
        encoding="utf-8",
    )
    called: list[str] = []
    results: dict[str, list[str]] = {"env_added": [], "config_added": [], "warnings": []}
    finish_migration_effects(
        [
            PrintNotice("  ✓ step notice"),
            MakeDir(parts=("logs", "curator")),
            ClearEnv(names=("LLM_MODEL",), notice_template="  ✓ cleared {name}", quiet=False),
            RemoveEnvIfEquals(
                name="TERMINAL_VERCEL_RUNTIME",
                value="node24",
                notice="  ✓ removed vercel runtime",
                quiet=False,
            ),
            lambda: called.append("legacy"),
        ],
        results,
    )

    assert (home / "logs" / "curator").is_dir()
    assert called == ["legacy"]
    out = capsys.readouterr().out
    assert "step notice" in out
    assert "cleared LLM_MODEL" in out
    assert "removed vercel runtime" in out
    env_text = (home / ".env").read_text(encoding="utf-8")
    assert "KEEP_ME=ok" in env_text
    assert "LLM_MODEL=old-model" not in env_text
    assert "TERMINAL_VERCEL_RUNTIME=node24" not in env_text

    apply_migration_effect(PrintNotice("direct"), results)
    assert "direct" in capsys.readouterr().out


def test_migrate_config_serializes_with_path_write_lock_and_skips_missing_config(tmp_path, monkeypatch):
    """migrate_config() waits on _path_write_lock, re-reads stamp, and skips the lock when config.yaml is absent."""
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

    entered = threading.Event()
    waiting_on_lock = threading.Event()
    release = threading.Event()
    save_calls: list[dict] = []
    real_save = cfg.save_config
    real_lock = cfg._path_write_lock

    def spy_save(*args, **kwargs):
        save_calls.append({"args": args})
        return real_save(*args, **kwargs)

    def spy_lock(target_path, label="environment"):
        if label == "config":
            waiting_on_lock.set()
        return real_lock(target_path, label)

    monkeypatch.setattr(cfg, "save_config", spy_save)

    def holder():
        with real_lock(config_path, "config"):
            entered.set()
            assert waiting_on_lock.wait(timeout=5.0)
            config_path.write_text(f"_config_version: {latest}\ndisplay:\n  skin: noir\n", encoding="utf-8")
            release.set()

    t = threading.Thread(target=holder)
    t.start()
    assert entered.wait(timeout=5.0)
    monkeypatch.setattr(cfg, "_path_write_lock", spy_lock)
    try:
        cfg.migrate_config(interactive=False, quiet=True)
    finally:
        waiting_on_lock.set()
        t.join(timeout=5.0)
    assert release.is_set()

    assert save_calls == []
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert data["_config_version"] == latest
    assert data["display"]["skin"] == "noir"


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores directory modes")
@pytest.mark.parametrize("quiet", [True, False])
def test_readonly_home_with_effects_acquires_config_lock_before_commit_read(tmp_path, monkeypatch, quiet):
    """A 0555 home with file-writing effects is secured and locked BEFORE reading the document to commit."""
    home = tmp_path / "ro-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("_config_version: 30\n", encoding="utf-8")
    (home / ".env").write_text("TERMINAL_VERCEL_RUNTIME=node24\n", encoding="utf-8")

    config_lock_depth = 0
    depth_at_commit_read: list[int] = []
    real_lock = cfg._path_write_lock
    real_commit = cfg.read_raw_config

    @contextmanager
    def spy_lock(target_path, label="environment"):
        nonlocal config_lock_depth
        with real_lock(target_path, label):
            if label == "config":
                config_lock_depth += 1
            try:
                yield
            finally:
                if label == "config":
                    config_lock_depth -= 1

    def spy_read_raw():
        depth_at_commit_read.append(config_lock_depth)
        return real_commit()

    monkeypatch.setattr(cfg, "_path_write_lock", spy_lock)
    monkeypatch.setattr(cfg, "read_raw_config", spy_read_raw)
    os.chmod(home, 0o555)
    try:
        cfg.migrate_config(interactive=False, quiet=quiet)
    finally:
        os.chmod(home, 0o755)

    # Probe read happened unlocked (0); the real commit read ran under the outer "config" lock (>= 1).
    assert depth_at_commit_read[-1] >= 1
    assert "TERMINAL_VERCEL_RUNTIME=node24" not in (home / ".env").read_text(encoding="utf-8")


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores directory modes")
def test_readonly_home_with_print_notice_only_stays_fail_closed(tmp_path, monkeypatch):
    """Stdout-only PrintNotice effects (quiet=False) never chmod a deliberately 0555 home."""
    home = tmp_path / "ro-notice-only"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    latest = MIGRATIONS[-1][0]
    (home / "config.yaml").write_text(
        f"_config_version: {latest}\nsecurity:\n  tirith_enabled: true\n",
        encoding="utf-8",
    )
    os.chmod(home, 0o555)
    try:
        with pytest.raises(PermissionError):
            cfg.migrate_config(interactive=False, quiet=False)
    finally:
        os.chmod(home, 0o755)
