import zipfile
from pathlib import Path

import pytest

from .helpers import _import, _ordered_config_backup, _restart_probe, _run, _undo_point


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("failure", ["cleanup", "late"])
def test_undo_preserves_receipt_after_late_config_failure(homes, monkeypatch, failure, retry):
    from hermes_cli.backup_keep_host import policy

    src, dst, tmp = homes
    profile = dst / "profiles/new"
    archive = _ordered_config_backup(monkeypatch, src, tmp, "profiles/new/.env",
                                     b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}", False)
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("profiles/new/gateway.json", '{"platforms":{"telegram":{"enabled":true,"token":"legacy"}}}')
    replace, unlink = policy.atomic_replace, Path.unlink

    def fail_late(source, target, *args, **kwargs):
        result = replace(source, target, *args, **kwargs)
        if target == profile / "config.yaml":
            raise OSError("after replacement")
        return result

    def fail_cleanup(path, *args, **kwargs):
        if path.parent == profile and path.name.startswith(".keep-host-") and (profile / "config.yaml").exists():
            raise OSError("stage cleanup failed")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as m:
        states = _restart_probe(m, profile, tmp)
        if failure == "late":
            m.setattr(policy, "atomic_replace", fail_late)
        else:
            m.setattr(Path, "unlink", fail_cleanup)
        assert _run(m, dst, archive, keep_host=True, messaging_off=True) == 1
    assert not states[0][0]
    assert (profile / "config.yaml").is_file()
    assert not (profile / "gateway.json").exists()
    assert not (profile / ".env").exists()
    undo = _undo_point(dst)
    if retry:
        _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
    _import(monkeypatch, dst, undo, keep_host=True)
    assert not profile.exists()
