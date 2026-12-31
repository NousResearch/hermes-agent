"""config.yaml backups: one dir, deduped, bounded — never a pile of siblings in HERMES_HOME."""
import os
from pathlib import Path

import pytest

from hermes_cli.config_backups import backup_config, list_config_backups


def test_repeat_backups_dedupe_and_rotate(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("model: a\n")
    stamps = iter(f"2026010100000{i}" for i in range(10))
    monkeypatch.setattr("hermes_cli.config_backups.time.strftime", lambda _fmt: next(stamps))

    first = backup_config(cfg, "pre-setup", keep=2)
    assert first is not None and first.parent == tmp_path / "backups" / "config"
    # Same bytes again → no new file (the hermes-setup-three-times case).
    assert backup_config(cfg, "pre-setup", keep=2) is None
    for i in range(3):
        cfg.write_text(f"model: {i}\n")
        backup_config(cfg, "pre-setup", keep=2)
    kept = list_config_backups(cfg, "pre-setup")
    assert len(kept) == 2 and kept[0].read_text() == "model: 2\n"
    # Nothing left beside config.yaml in the home root.
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == ["config.yaml"]


def test_same_size_edit_within_one_mtime_tick_is_still_backed_up(tmp_path: Path, monkeypatch):
    # Coarse-timestamp filesystems leave an immediate rewrite with the old mtime; dedupe must
    # compare content, not trust a (size, mtime) signature.
    cfg = tmp_path / "config.yaml"
    cfg.write_text("model: a\n")
    stamps = iter(f"2026010100000{i}" for i in range(10))
    monkeypatch.setattr("hermes_cli.config_backups.time.strftime", lambda _fmt: next(stamps))

    assert backup_config(cfg, "pre-setup") is not None
    assert backup_config(cfg, "pre-setup") is None
    before = cfg.stat()
    cfg.write_text("model: b\n")
    os.utime(cfg, ns=(before.st_atime_ns, before.st_mtime_ns))

    second = backup_config(cfg, "pre-setup")
    assert second is not None and second.read_text() == "model: b\n"


def test_different_sizes_never_read_either_file(tmp_path: Path, monkeypatch):
    # A newest copy of another size is already known to differ; reading a planted large one whole
    # would scale memory with the file (#180420).
    cfg = tmp_path / "config.yaml"
    cfg.write_text("model: a\n")
    root = tmp_path / "backups" / "config"
    root.mkdir(parents=True)
    (root / "config.yaml.good.20260101-000000").write_text("model: a much longer line\n")
    stamps = iter(f"2026010100000{i}" for i in range(10))
    monkeypatch.setattr("hermes_cli.config_backups.time.strftime", lambda _fmt: next(stamps))
    # The backend bootstrap reads the home's .env once per process; warm it so the guard below
    # covers only what the dedupe itself would read.
    from hermes_cli.config_backend import supports_file_tooling
    supports_file_tooling()

    def no_reads(self):
        raise AssertionError(f"read_bytes() on {self}")

    monkeypatch.setattr(Path, "read_bytes", no_reads)
    dest = backup_config(cfg, "good")
    assert dest is not None and dest.read_text() == "model: a\n"


def test_legacy_siblings_move_but_user_named_copies_stay(tmp_path: Path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("model: a\n")
    for name in ("config.yaml.bak.1778718391", "config.yaml.corrupt.20260729-093706.bak",
                 "config.yaml.bak-pre-migrate-xai-20260515-120000"):
        (tmp_path / name).write_text("old")
    (tmp_path / "config.yaml.bak-my-note").write_text("mine")

    backup_config(cfg, "corrupt")

    root = tmp_path / "backups" / "config"
    assert (root / "config.yaml.bak.1778718391").exists()
    assert (root / "config.yaml.corrupt.20260729-093706.bak").exists()
    assert (tmp_path / "config.yaml.bak-my-note").read_text() == "mine"
    assert not list(tmp_path.glob("config.yaml.bak.*")) and not list(tmp_path.glob("config.yaml.corrupt.*"))


@pytest.mark.platforms("posix")
def test_backup_of_world_readable_config_is_owner_only(tmp_path: Path, monkeypatch):
    # copy2 preserves the source mode; a config.yaml left 0644 by an editor must not yield a
    # world-readable backup of the user's credentials (#148317).
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: False)
    monkeypatch.setattr("hermes_cli.config._container_or_chmod_skipped", lambda: False)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("api_key: secret\n")
    os.chmod(cfg, 0o644)

    dest = backup_config(cfg, "pre-setup")

    assert dest is not None
    assert dest.stat().st_mode & 0o777 == 0o600


@pytest.mark.platforms("posix")
def test_swept_legacy_backup_becomes_owner_only(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: False)
    monkeypatch.setattr("hermes_cli.config._container_or_chmod_skipped", lambda: False)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("api_key: secret\n")
    legacy = tmp_path / "config.yaml.bak.20260101-000000"
    legacy.write_text("api_key: old\n")
    os.chmod(legacy, 0o644)

    backup_config(cfg, "pre-setup")

    moved = tmp_path / "backups" / "config" / legacy.name
    assert moved.stat().st_mode & 0o777 == 0o600


@pytest.mark.platforms("posix")
def test_backups_written_before_the_fix_lose_world_access(tmp_path: Path, monkeypatch):
    # A reason that never fires again never rotates its old 0644 copy out; any later backup secures it.
    # Group bits stay (shared-group homes), as for config.yaml writes (#59726).
    monkeypatch.setattr("hermes_constants.get_managed_system", lambda *a, **k: None)
    monkeypatch.setattr("hermes_constants._container_or_chmod_skipped", lambda: False)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("api_key: secret\n")
    root = tmp_path / "backups" / "config"
    root.mkdir(parents=True)
    world = root / "config.yaml.pre-setup.20260101-000000"
    world.write_text("api_key: old\n")
    os.chmod(world, 0o644)
    shared = root / "config.yaml.corrupt.20260101-000000"
    shared.write_text("api_key: old\n")
    os.chmod(shared, 0o640)

    backup_config(cfg, "good")

    assert world.stat().st_mode & 0o777 == 0o640
    assert shared.stat().st_mode & 0o777 == 0o640


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("source_mode", "expected"), [(0o644, 0o640), (0o660, 0o660), (0o600, 0o600)])
def test_container_backups_lose_world_access_and_keep_group_access(tmp_path: Path, monkeypatch, source_mode, expected):
    # The live file may be shared with another service user in a container, so only its copies are
    # narrowed, and only by the world bits (#157943).
    monkeypatch.setattr("hermes_constants._detect_container", lambda: True)
    cfg = tmp_path / "config.yaml"
    legacy = tmp_path / "config.yaml.bak.20260101-000000"
    older = tmp_path / "backups" / "config" / "config.yaml.pre-setup.20260101-000000"
    older.parent.mkdir(parents=True)
    for path in (cfg, legacy, older):
        path.write_text("api_key: secret\n")
        path.chmod(source_mode)

    dest = backup_config(cfg, "good")

    assert dest is not None
    for copy in (dest, older, older.with_name(legacy.name)):
        assert copy.stat().st_mode & 0o777 == expected, copy
    assert cfg.stat().st_mode & 0o777 == source_mode


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("backed_up", ["config.yaml", ".env"])
def test_a_container_backup_narrows_older_copies_of_every_config_file(tmp_path: Path, monkeypatch, backed_up):
    # Routine backups are of config.yaml only, and a .env backup sweeps old config.yaml copies in.
    monkeypatch.setattr("hermes_constants._detect_container", lambda: True)
    root = tmp_path / "backups" / "config"
    root.mkdir(parents=True)
    live = tmp_path / backed_up
    legacy = tmp_path / "config.yaml.bak.20260101-000000"
    older = [root / f"{name}.pre-docker-migrate.20260101-000000" for name in ("config.yaml", ".env")]
    for path in (live, legacy, *older):
        path.write_text("API_KEY: secret\n")
        path.chmod(0o644)

    assert backup_config(live, "good") is not None

    assert {p.name: oct(p.stat().st_mode & 0o777) for p in (*older, root / legacy.name)} == {
        p.name: "0o640" for p in (*older, legacy)}
    assert live.stat().st_mode & 0o777 == 0o644


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("name", "value"), [("HERMES_MANAGED", "nixos"), ("HERMES_SKIP_CHMOD", "1")])
def test_backups_keep_their_mode_where_hermes_must_not_chmod(tmp_path: Path, monkeypatch, name, value):
    monkeypatch.setattr("hermes_constants._detect_container", lambda: True)
    monkeypatch.setenv(name, value)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("api_key: secret\n")
    cfg.chmod(0o644)

    dest = backup_config(cfg, "good")

    assert dest is not None and dest.stat().st_mode & 0o777 == 0o644


@pytest.mark.platforms("posix")
def test_backup_pass_never_chmods_through_a_planted_link(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("hermes_constants.get_managed_system", lambda *a, **k: None)
    monkeypatch.setattr("hermes_constants._container_or_chmod_skipped", lambda: False)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("api_key: secret\n")
    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    os.chmod(outside, 0o644)
    root = tmp_path / "backups" / "config"
    root.mkdir(parents=True)
    (root / "config.yaml.pre-setup.20260101-000000").symlink_to(outside)

    backup_config(cfg, "good")

    assert outside.stat().st_mode & 0o777 == 0o644


def test_good_backup_rotation_retains_large_copy_after_shrink(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    large = "model:\n  default: a\n" + ("# pad\n" * 300)
    cfg.write_text(large)
    stamps = iter(f"20260101-00000{i}" for i in range(10))
    monkeypatch.setattr("hermes_cli.config_backups.time.strftime", lambda _fmt: next(stamps))

    orig = backup_config(cfg, "good", keep=2)
    assert orig is not None
    for i in range(4):
        cfg.write_text(f"platform_toolsets:\n  cli: [web_{i}]\n")
        backup_config(cfg, "good", keep=2)
    kept = list_config_backups(cfg, "good")
    assert orig in kept and orig.read_text() == large
    assert len(kept) == 3  # keep=2 newest + 1 spared large copy


def test_save_config_backs_up_before_shrink(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from hermes_cli.config import save_config
    cfg = tmp_path / "config.yaml"
    original = (
        "model:\n  default: gemini-4-neon\n"
        "plugins:\n  enabled: [advanced-delegation]\n"
        "delegation:\n  backend: model_map\n"
        + ("# user notes\n" * 100)
    )
    cfg.write_text(original)
    save_config({"platform_toolsets": {"cli": ["web"]}})
    pre_shrink = list_config_backups(cfg, "pre-shrink")
    assert len(pre_shrink) == 1 and pre_shrink[0].read_text() == original


def test_good_backup_rotation_retains_largest_across_two_stage_shrink(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    stamps = iter(f"20260101-0000{i:02d}" for i in range(20))
    monkeypatch.setattr("hermes_cli.config_backups.time.strftime", lambda _fmt: next(stamps))

    full = "model:\n  default: full\n" + ("# full\n" * 1200)
    cfg.write_text(full)
    orig = backup_config(cfg, "good", keep=2)
    for i in range(3):
        cfg.write_text(f"model:\n  default: mid_{i}\n" + ("# mid\n" * 300))
        backup_config(cfg, "good", keep=2)
    for i in range(4):
        cfg.write_text(f"platform_toolsets:\n  cli: [web_{i}]\n")
        backup_config(cfg, "good", keep=2)
    assert orig in list_config_backups(cfg, "good")


@pytest.mark.parametrize(
    "original, proposed",
    [
        ("model:\n  default: a\nplatform_toolsets:\n  cli: [web]\n", {"platform_toolsets": {"cli": ["web"]}}),
        ("a: 1\nb: 2\nc: 3\nd: 4\n", {"a": 1, "b": 2}),
    ],
)
def test_save_config_backs_up_single_anchor_or_half_key_drop(tmp_path: Path, monkeypatch, original, proposed):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from hermes_cli.config import save_config
    cfg = tmp_path / "config.yaml"
    body = original + ("# pad\n" * 200)
    cfg.write_text(body)
    save_config(proposed)
    pre_shrink = list_config_backups(cfg, "pre-shrink")
    assert len(pre_shrink) == 1 and pre_shrink[0].read_text() == body
