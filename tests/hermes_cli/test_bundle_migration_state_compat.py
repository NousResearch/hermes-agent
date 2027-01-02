"""Saved-state compatibility (D7b) gate tests for hermes_cli.bundle_migration (HACORE-893 Slice 2)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from hermes_cli.bundle_migration import migrate_from_source
from hermes_cli.bundle_migration.__main__ import main as module_main
from hermes_cli.bundle_migration.models import SourceServiceRef
from hermes_cli.bundle_migration.shim_repair import repair_dangling_source_shims
from persistence_assembly import store_schema_version
from session_rules.state_compat import FEATURE_MARKER_PREFIX, WRITER_KEY, release_for
from tests.hermes_cli.bundle_migration_test_support import _fake_bundle_root, _init_source_repo, _seed_hermes_home


def _write_state_db(
    db_path: Path,
    *,
    schema_version: int,
    features: tuple[str, ...] = (),
    writer_raw: str | None = None,
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER);"
            "DELETE FROM schema_version;"
            "CREATE TABLE IF NOT EXISTS state_meta (key TEXT PRIMARY KEY, value TEXT);"
            "DELETE FROM state_meta;"
        )
        conn.execute("INSERT INTO schema_version (version) VALUES (?)", (schema_version,))
        for feat in features:
            conn.execute(
                "INSERT INTO state_meta (key, value) VALUES (?, ?)",
                (f"{FEATURE_MARKER_PREFIX}{feat}", "1"),
            )
        if writer_raw is not None:
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (WRITER_KEY, writer_raw))
        else:
            record = release_for(schema_version, frozenset(features)).to_record()
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (WRITER_KEY, json.dumps(record)))
        conn.commit()
    finally:
        conn.close()


def _write_source_shim(fake_home: Path, source_root: Path) -> tuple[Path, str]:
    shim = fake_home / ".local" / "bin" / "hermes"
    shim.parent.mkdir(parents=True, exist_ok=True)
    content = f'#!/bin/sh\nexec "{source_root}/.hermes/bin/hermes" "$@"\n'
    shim.write_text(content, encoding="utf-8")
    shim.chmod(0o755)
    return shim, content


def _stub_bundled_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from pm import environments

    bundle_root = _fake_bundle_root(tmp_path)
    payload_bin = bundle_root.parent / "bin"
    payload_bin.mkdir(parents=True, exist_ok=True)
    bundled_cli = payload_bin / "hermes"
    bundled_cli.write_text("#!/bin/sh\necho bundled\n", encoding="utf-8")
    bundled_cli.chmod(0o755)
    monkeypatch.setattr(environments, "payload_command_dir", lambda _: payload_bin)
    return bundle_root


def test_migrate_refuses_incompatible_downgrade_even_with_confirmed_downgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _stub_bundled_cli(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root, version="0.99.0")
    shim, shim_text = _write_source_shim(fake_home, source_root)
    bundle_schema = store_schema_version()
    assert isinstance(bundle_schema, int)
    _write_state_db(hermes_home / "state.db", schema_version=bundle_schema + 5, features=("future_feature_x",))

    stopped: list[int] = []
    removed: list[str] = []
    result = migrate_from_source(
        source_root=source_root,
        hermes_home=hermes_home,
        delete_checkout=False,
        confirmed_downgrade=True,
        bundle_version="0.25.0",
        running_bundle_root=bundle_root,
        platform="linux",
        stop_pids_fn=lambda pids, _home, _w: stopped.extend(pids) or list(pids),
        remove_service_fn=lambda svc, _plat, _w: removed.append(svc.identifier) or True,
    )
    assert result.ok is False
    assert result.status == "refused"
    assert getattr(result, "stop_class", None) == "incompatible_saved_state"
    assert "future_feature_x" in (result.error or "")
    assert shim.read_text(encoding="utf-8") == shim_text
    assert source_root.is_dir()
    assert stopped == [] and removed == []

    rc = module_main(
        [
            "migrate",
            "--source-root",
            str(source_root),
            "--bundle-version",
            "0.25.0",
            "--yes",
            "--keep-checkout",
            "--confirmed-downgrade",
            "--json",
        ]
    )
    assert rc == 4
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["status"] == "refused"
    assert payload.get("stop_class") == "incompatible_saved_state"
    assert shim.read_text(encoding="utf-8") == shim_text


@pytest.mark.parametrize("direction", ["upgrade", "same_schema", "sibling_profile"])
def test_migrate_refuses_incompatible_upgrade_same_schema_and_sibling_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direction: str
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root, version="0.20.0")
    shim, shim_text = _write_source_shim(fake_home, source_root)
    bundle_schema = store_schema_version()
    assert isinstance(bundle_schema, int)

    if direction == "upgrade":
        _write_state_db(hermes_home / "state.db", schema_version=max(1, bundle_schema - 1), features=("retired_feat_y",))
    elif direction == "same_schema":
        _write_state_db(hermes_home / "state.db", schema_version=bundle_schema, features=("side_feat_z",))
    else:
        work_home = hermes_home / "profiles" / "work"
        work_home.mkdir(parents=True)
        (work_home / "config.yaml").write_text("model: {}\n", encoding="utf-8")
        _write_state_db(work_home / "state.db", schema_version=bundle_schema + 2, features=("sibling_feat_w",))

    from hermes_cli.bundle_migration import inspect as inspect_mod

    fake_svc = SourceServiceRef(kind="systemd_user", profile="default", identifier="hermes-gateway.service", path=None)
    monkeypatch.setattr(inspect_mod, "discover_source_services_with_foreign", lambda *_a, **_kw: ([fake_svc], False))
    removed: list[str] = []
    result = migrate_from_source(
        source_root=source_root,
        hermes_home=hermes_home,
        delete_checkout=False,
        running_bundle_root=_fake_bundle_root(tmp_path),
        platform="linux",
        remove_service_fn=lambda svc, _plat, _w: removed.append(svc.identifier) or True,
        reregister_service_fn=lambda *_a: True,
    )
    assert result.ok is False
    assert result.status == "refused"
    if direction == "same_schema":
        assert getattr(result, "stop_class", None) == "state_compat_unverified"
    else:
        assert getattr(result, "stop_class", None) == "incompatible_saved_state"
    if direction == "sibling_profile":
        assert "work" in (result.error or "")
        assert "sibling_feat_w" in (result.error or "")
    assert shim.read_text(encoding="utf-8") == shim_text
    assert removed == []


@pytest.mark.parametrize("kind", ["corrupt_writer", "symlink"])
def test_migrate_refuses_unverified_state_db_without_modifying_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _stub_bundled_cli(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root, version="0.24.0")
    shim, shim_text = _write_source_shim(fake_home, source_root)
    bundle_schema = store_schema_version()
    assert isinstance(bundle_schema, int)

    if kind == "corrupt_writer":
        _write_state_db(hermes_home / "state.db", schema_version=bundle_schema, writer_raw="{not-json")
    else:
        if pytest.importorskip("os").name == "nt":
            pytest.skip("POSIX symlink fixture")
        real_db = tmp_path / "outside.db"
        _write_state_db(real_db, schema_version=bundle_schema)
        (hermes_home / "state.db").symlink_to(real_db)

    result = migrate_from_source(
        source_root=source_root,
        hermes_home=hermes_home,
        delete_checkout=False,
        confirmed_downgrade=True,
        running_bundle_root=bundle_root,
        platform="linux",
    )
    assert result.ok is False
    assert result.status == "refused"
    assert getattr(result, "stop_class", None) == "state_compat_unverified"
    assert shim.read_text(encoding="utf-8") == shim_text


def test_migrate_allows_supported_feature_marker_and_noop_without_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    bundle_schema = store_schema_version()
    assert isinstance(bundle_schema, int)

    # No-op when nothing exists to migrate (even if state.db is incompatible, nothing is switched).
    _write_state_db(hermes_home / "state.db", schema_version=bundle_schema + 1, features=("future_noop",))
    noop = migrate_from_source(
        hermes_home=hermes_home,
        delete_checkout=False,
        running_bundle_root=bundle_root,
        platform="linux",
    )
    assert noop.ok is True and noop.status == "nothing_to_migrate"

    # Supported marker passes cleanly.
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root, version="0.24.0")
    _write_source_shim(fake_home, source_root)
    _write_state_db(hermes_home / "state.db", schema_version=bundle_schema, features=("worker_execution",))
    ok = migrate_from_source(
        source_root=source_root,
        hermes_home=hermes_home,
        delete_checkout=False,
        running_bundle_root=bundle_root,
        platform="linux",
    )
    assert ok.ok is True and ok.status == "switched_only"
    assert not (fake_home / ".local" / "bin" / "hermes").exists()


@pytest.mark.platforms("linux", "macos")
def test_repair_dangling_shims_and_dangling_cleanup_refuse_incompatible_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    missing_source = hermes_home / "hermes-agent"
    shim, shim_text = _write_source_shim(fake_home, missing_source)
    bundle_schema = store_schema_version()
    assert isinstance(bundle_schema, int)
    _write_state_db(hermes_home / "state.db", schema_version=bundle_schema + 3, features=("future_repair_feat",))

    bundle_root = _stub_bundled_cli(tmp_path, monkeypatch)

    repaired = repair_dangling_source_shims(hermes_home=hermes_home, platform="linux")
    assert repaired.ok is False
    assert repaired.status == "refused"
    assert getattr(repaired, "stop_class", None) == "incompatible_saved_state"
    assert shim.read_text(encoding="utf-8") == shim_text

    rc = module_main(["migrate", "--yes", "--keep-checkout", "--repair-dangling-shims", "--json"])
    assert rc == 4
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False and payload["status"] == "refused"
    assert payload.get("stop_class") == "incompatible_saved_state"
    assert shim.read_text(encoding="utf-8") == shim_text

    dangling = migrate_from_source(
        hermes_home=hermes_home,
        delete_checkout=False,
        running_bundle_root=bundle_root,
        platform="linux",
    )
    assert dangling.ok is False
    assert dangling.status == "refused"
    assert getattr(dangling, "stop_class", None) == "incompatible_saved_state"
    assert shim.read_text(encoding="utf-8") == shim_text


@pytest.mark.platforms("linux", "macos")
def test_require_compatible_returns_d7b_exit_4_for_newer_schema_with_unsupported_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root, version="0.99.0")
    shim, shim_text = _write_source_shim(fake_home, source_root)
    bundle_schema = store_schema_version()
    assert isinstance(bundle_schema, int)
    _write_state_db(hermes_home / "state.db", schema_version=bundle_schema + 1, features=("future_raced_feat",))
    bundle_root = _stub_bundled_cli(tmp_path, monkeypatch)

    result = migrate_from_source(
        source_root=source_root,
        hermes_home=hermes_home,
        delete_checkout=False,
        running_bundle_root=bundle_root,
        bundle_version="0.25.0",
        require_compatible=True,
        platform="linux",
    )
    assert result.ok is False and result.status == "refused"
    assert getattr(result, "stop_class", None) == "incompatible_saved_state"
    assert shim.read_text(encoding="utf-8") == shim_text

    rc = module_main(
        [
            "migrate",
            "--source-root",
            str(source_root),
            "--yes",
            "--keep-checkout",
            "--require-compatible",
            "--bundle-version",
            "0.25.0",
            "--json",
        ]
    )
    assert rc == 4
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False and payload["status"] == "refused"
    assert payload.get("stop_class") == "incompatible_saved_state"
    assert shim.read_text(encoding="utf-8") == shim_text
