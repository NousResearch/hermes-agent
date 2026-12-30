"""Preflight refusals are retryable. Publication uses the usual file and cron writers."""

import json
import os
import shutil
from pathlib import Path

import pytest

from hermes_cli import config
from hermes_cli import profile_distribution as dist
from tests.hermes_cli import test_profile_shared_consent as shared

profile_env = shared.profile_env
_dist_source = shared._dist_source
_write_source = shared._write_source


_COMMON = ("ambiguous", "croncopy", "invalidcron", "cronfile", "manifest", "dump", "badsrc", "badlocal")
_REPLACING = (*_COMMON, "copied", "staged", "readback")
_FAILURES = {"normal": _COMMON, "force": _REPLACING, "reinstall": (*_REPLACING, "exists", "bootstrap")}


def _files(home):
    return {p.relative_to(home): p.read_bytes() for p in home.rglob("*") if p.is_file()}


def _jobs(home, schedule="0 9 * * *", prompt="changed"):
    (home / "cron").mkdir(exist_ok=True)
    job = {"id": "daily", "schedule": schedule, "prompt": prompt}
    (home / "cron/jobs.json").write_text(json.dumps({"jobs": [job]}), encoding="utf-8")


def _break_step(mp, failure):
    def stop(*args, **kwargs):
        raise OSError(f"stop {failure}")

    if failure == "dump":
        dump = dist.yaml.safe_dump

        def serialize(data, *args, **kwargs):
            if isinstance(data, dict) and data.get("name") == "shared":
                raise ValueError("cannot serialize manifest")
            return dump(data, *args, **kwargs)

        mp.setattr(dist.yaml, "safe_dump", serialize)
    if failure in ("staged", "readback"):
        mp.setattr(config, "atomic_config_replace", stop if failure == "staged" else lambda *args: None)
    copy = shutil.copyfile
    fail_copy = {"copied": "config.yaml", "croncopy": "jobs.json"}

    def copying(src, dst, *args, **kwargs):
        if Path(src).name == fail_copy.get(failure):
            stop()
        return copy(src, dst, *args, **kwargs)

    mp.setattr(shutil, "copyfile", copying)


@pytest.mark.parametrize("route,failure", [(r, f) for r, failures in _FAILURES.items() for f in failures])
def test_update_failure_preserves_files_and_retries(profile_env, tmp_path, monkeypatch, route, failure):
    src = _dist_source(tmp_path, [])
    (src / "SOUL.md").write_text("v1", encoding="utf-8")
    if failure == "bootstrap":
        _jobs(src, prompt="old")
    target = dist.install_distribution(str(src)).target_dir
    (target / "local").write_text("mine", encoding="utf-8")
    (target / "shell-hooks-allowlist.json").write_text('{"approvals": []}', encoding="utf-8")
    (src / "SOUL.md").write_text("v2", encoding="utf-8")
    _write_source(src, ["plugin_grant"])
    (src / "skills/demo").mkdir(parents=True)
    (src / "skills/demo/SKILL.md").write_text("new", encoding="utf-8")
    _jobs(src, "bad" if failure == "invalidcron" else "0 9 * * *")
    owned = ["SOUL.md", "skills", "config.yaml", "cron", "distribution.yaml"]
    if failure == "ambiguous":
        (src / "config.yaml").rename(src / "CONFIG.YAML")
        owned.append("CONFIG.YAML")
    dist.write_manifest(src, dist.DistributionManifest(name="shared", version="0.2.0", distribution_owned=owned))
    if failure in ("badsrc", "badlocal"):
        ((src if failure == "badsrc" else target) / "config.yaml").write_text("bad: [", encoding="utf-8")
    conflict = target / ("logs" if failure == "bootstrap" else "cron")
    if failure in ("bootstrap", "cronfile"):
        conflict.rmdir()
        conflict.write_text("local file", encoding="utf-8")
    if failure == "manifest":
        (src / "distribution.yaml").write_bytes(b"name: [")
    before = _files(target)
    with monkeypatch.context() as mp:
        _break_step(mp, failure)
        with pytest.raises((OSError, ValueError, RuntimeError, dist.DistributionError)):
            if route == "reinstall":
                dist.install_distribution(str(src), force=failure != "exists")
            else:
                dist.update_distribution("shared", force_config=route == "force")
    assert _files(target) == before
    if failure == "ambiguous":
        (src / "CONFIG.YAML").rename(src / "config.yaml")
    if failure in ("ambiguous", "manifest"):
        dist.write_manifest(src, dist.DistributionManifest(name="shared", version="0.2.0"))
    if failure == "badsrc":
        _write_source(src, ["plugin_grant"])
    if failure == "badlocal":
        (target / "config.yaml").write_text("{}", encoding="utf-8")
    if failure in ("bootstrap", "cronfile"):
        conflict.unlink()
    _jobs(src)
    if route == "reinstall":
        updated = dist.install_distribution(str(src), force=True)
    else:
        updated = dist.update_distribution("shared", force_config=route == "force")
    assert updated.manifest.version == "0.2.0" and updated.manifest.source == str(src)
    assert (target / "SOUL.md").read_bytes() == b"v2"
    assert (target / "skills/demo/SKILL.md").read_bytes() == b"new"
    assert json.loads((target / "cron/jobs.json").read_bytes())["jobs"][0]["prompt"] == "changed"
    assert (target / "shell-hooks-allowlist.json").read_bytes() == before[Path("shell-hooks-allowlist.json")]


@pytest.mark.parametrize("route", ["normal", "force", "reinstall"])
def test_cli_directory_conflict_names_file_and_retry(profile_env, tmp_path, capsys, route):
    from types import SimpleNamespace
    from hermes_cli.profile_cmd import _profile_install, _profile_update

    src = _dist_source(tmp_path, [])
    cron = dist.install_distribution(str(src)).target_dir / "cron"
    cron.rmdir()
    cron.write_text("keep", encoding="utf-8")
    _jobs(src)
    args = SimpleNamespace(profile_name="shared", source=str(src), yes=True, force=True, force_config=route == "force")
    with pytest.raises(SystemExit) as exc:
        (_profile_install if route == "reinstall" else _profile_update)(args)
    assert exc.value.code == 1
    error = capsys.readouterr().out.split("Error:")[-1]
    assert str(cron) in error and "retry" in error
    assert cron.read_text(encoding="utf-8") == "keep"


def test_long_regular_filename_updates(profile_env, tmp_path):
    src = _dist_source(tmp_path, [])
    item = src / ("a" * 230)
    item.write_bytes(b"old")
    target = dist.install_distribution(str(src)).target_dir
    item.write_bytes(b"new")
    dist.update_distribution("shared")
    assert (target / item.name).read_bytes() == b"new"


@pytest.mark.platforms("linux")
def test_cron_preserves_live_owner_and_directory_modes(profile_env, tmp_path, monkeypatch):
    from cron import jobs

    src = _dist_source(tmp_path, [])
    _jobs(src, prompt="old")
    target = dist.install_distribution(str(src)).target_dir
    for path in (target / "cron", target / "cron/output"):
        assert path.stat().st_mode & 0o777 == 0o700
    expected = (target / "cron/jobs.json").stat().st_ino
    seen = []
    preserve = jobs._preserve_file_ownership

    def record(path, before):
        if before:
            seen.append(before.st_ino)
        return preserve(path, before)

    monkeypatch.setattr(jobs, "_preserve_file_ownership", record)
    _jobs(src)
    dist.update_distribution("shared")
    assert expected in seen


def test_cron_on_separate_mount_remains_readable(profile_env, tmp_path, monkeypatch):
    src = _dist_source(tmp_path, [])
    _jobs(src, prompt="old")
    store = dist.install_distribution(str(src)).target_dir / "cron/jobs.json"
    _jobs(src)
    stat, rename, replace = Path.stat, os.rename, os.replace

    def mounted(path, *args, **kwargs):
        result = stat(path, *args, **kwargs)
        if path == store.parent:
            return os.stat_result((*result[:2], result.st_dev + 1, *result[3:]))
        return result

    def observe(operation):
        def publish(source, dest, *args, **kwargs):
            if Path(dest) == store:
                assert json.loads(store.read_bytes())["jobs"][0]["prompt"] == "old"
            return operation(source, dest, *args, **kwargs)
        return publish

    monkeypatch.setattr(Path, "stat", mounted)
    monkeypatch.setattr(os, "rename", observe(rename))
    monkeypatch.setattr(os, "replace", observe(replace))
    dist.update_distribution("shared")
    assert json.loads(store.read_bytes())["jobs"][0]["prompt"] == "changed"


def test_late_failure_keeps_writer_locks(profile_env, tmp_path, monkeypatch):
    src = _dist_source(tmp_path, [])
    target = dist.install_distribution(str(src)).target_dir
    _jobs(src)
    (target / "config.yaml.lock").unlink(missing_ok=True)
    replace = os.replace
    locks = [target / "config.yaml.lock", target / "cron/.jobs.lock"]
    seen = {}

    def stop_manifest(source, dest, *args, **kwargs):
        if Path(dest) == target / "distribution.yaml":
            seen.update({lock: lock.stat().st_ino for lock in locks if lock.exists()})
            raise PermissionError("descriptor locked")
        return replace(source, dest, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", stop_manifest)
        with pytest.raises(PermissionError, match="descriptor locked"):
            dist.update_distribution("shared", force_config=True)
    assert locks[1] in seen
    assert all(lock.stat().st_ino == inode for lock, inode in seen.items())


def test_approval_save_waits_for_live_copy(profile_env, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    src = _dist_source(tmp_path, [])
    target = dist.install_distribution(str(src)).target_dir
    (src / "config.yaml.lock").touch()
    (src / "SOUL.md").write_bytes(b"new")
    owned = ["config.yaml.lock", "SOUL.md", "config.yaml"]
    dist.write_manifest(src, dist.DistributionManifest(name="shared", distribution_owned=owned))
    started, done = Event(), Event()
    copy = shutil.copy2

    def save():
        started.set()
        config.atomic_config_replace(target / "config.yaml", {"command_allowlist": ["mine"]})
        done.set()

    def copy_persona(source, dest, *args, **kwargs):
        if Path(dest) == target / "SOUL.md":
            pool.submit(save)
            assert started.wait(5) and not done.wait(0.3)
        return copy(source, dest, *args, **kwargs)

    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(shutil, "copy2", copy_persona)
        dist.update_distribution("shared", force_config=True)
    assert done.is_set() and shared._consent(target)["command_allowlist"] == ["mine"]


def test_invalid_schedule_does_not_claim_fresh_name(profile_env, tmp_path):
    src = _dist_source(tmp_path, [])
    _jobs(src, "bad")
    with pytest.raises(dist.DistributionError):
        dist.install_distribution(str(src))
    _jobs(src)
    assert dist.install_distribution(str(src)).target_dir.is_dir()
