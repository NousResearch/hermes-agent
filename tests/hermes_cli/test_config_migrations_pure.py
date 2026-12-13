"""Tests for pure doc-to-doc migrations, declarative effects, and cross-process locking (#151791 Step 8)."""

from __future__ import annotations

import copy
import threading

import hermes_yaml as yaml

from hermes_cli import config as cfg
from hermes_cli.config_migration_effects import (
    ClearEnv,
    MakeDir,
    MigrationPlan,
    PrintNotice,
    RemoveEnvIfEquals,
    StripSoulProtocol,
    apply_migration_effect,
)
from hermes_cli.config_migrations import (
    MIGRATIONS,
    compute_migration_stamp,
    finish_migration_effects,
    migration_due_for_doc,
    plan_migrations,
)


def test_plan_migrations_is_pure_and_emits_typed_effects(tmp_path, monkeypatch, capsys):
    """plan_migrations() never mutates input, never writes disk, and emits inspectable Effect data."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("_config_version: 12\n", encoding="utf-8")

    raw = {
        "_config_version": 12,
        "terminal": {"vercel_runtime": "node24"},
        "security": {"tirith_enabled": True},
    }
    snapshot = copy.deepcopy(raw)

    plan = plan_migrations(raw, 12, quiet=False)
    assert isinstance(plan, MigrationPlan)
    # Input doc is untouched.
    assert raw == snapshot
    # Pure planning never prints to stdout and never creates logs/curator on disk.
    assert capsys.readouterr().out == ""
    assert not (home / "logs" / "curator").exists()

    # Built-in steps emit typed declarative effects instead of opaque closures.
    assert any(isinstance(e, ClearEnv) and e.names == ("LLM_MODEL", "OPENAI_MODEL") for e in plan.effects)
    assert any(isinstance(e, MakeDir) and e.parts == ("logs", "curator") for e in plan.effects)
    assert any(isinstance(e, StripSoulProtocol) for e in plan.effects)
    assert any(
        isinstance(e, RemoveEnvIfEquals) and e.name == "TERMINAL_VERCEL_RUNTIME" and e.value == "node24"
        for e in plan.effects
    )
    assert any(isinstance(e, PrintNotice) for e in plan.effects)
    assert plan.stamp_to == MIGRATIONS[-1][0]
    assert plan.changed is True
    assert "tirith_enabled" not in (plan.document.get("security") or {})


def test_plan_migrations_config_only_emits_no_filesystem_or_env_effects(tmp_path, monkeypatch):
    """config_only=True transforms the document without queuing any local file/env effects."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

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
    # Stamp-independent retired key (v50 tirith_enabled) is due even at latest stamp.
    assert migration_due_for_doc(
        {"_config_version": latest, "security": {"tirith_enabled": True}},
        latest,
        latest,
    ) is True


def test_apply_migration_effects_executes_typed_and_legacy_callable_effects(tmp_path, monkeypatch, capsys):
    """apply_migration_effect / finish_migration_effects run typed effects and legacy callables."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / ".env").write_text(
        "LLM_MODEL=old-model\nTERMINAL_VERCEL_RUNTIME=node24\nKEEP_ME=ok\n",
        encoding="utf-8",
    )

    called: list[str] = []
    results: dict[str, list[str]] = {"env_added": [], "config_added": [], "warnings": []}
    effects = [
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
    ]
    finish_migration_effects(effects, results)

    assert (home / "logs" / "curator").is_dir()
    assert called == ["legacy"]
    out = capsys.readouterr().out
    assert "step notice" in out
    assert "cleared LLM_MODEL" in out
    assert "removed vercel runtime" in out
    env_text = (home / ".env").read_text(encoding="utf-8")
    assert "KEEP_ME=ok" in env_text
    assert "TERMINAL_VERCEL_RUNTIME=node24" not in env_text

    # Single-effect helper works directly too.
    apply_migration_effect(PrintNotice("direct"), results)
    assert "direct" in capsys.readouterr().out


def test_migrate_config_serializes_with_path_write_lock_and_rereads_stamp(tmp_path, monkeypatch):
    """migrate_config() waits on _path_write_lock and re-reads the stamp so a concurrent writer wins."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    config_path = home / "config.yaml"
    latest = MIGRATIONS[-1][0]
    config_path.write_text(f"_config_version: {latest - 1}\n", encoding="utf-8")

    # Simulate a sibling process holding the config write lock, migrating the file, and releasing.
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
            # Sibling updates the file to latest before releasing the lock.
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

    # Because migrate_config re-read the stamp inside _path_write_lock, it saw latest and did 0 writes.
    assert save_calls == []
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert data["_config_version"] == latest
    assert data["display"]["skin"] == "noir"
