import os
import zipfile
from pathlib import Path

import pytest

from .helpers import (
    _backup,
    _fresh_telegram,
    _import,
    _restart_probe,
    _run,
    _undo_point,
    _write,
)


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("failure", ["journal", "generated", "interrupt", "archived"])
def test_legacy_publication_waits_for_config_and_ownership(homes, monkeypatch, failure, retry):
    from hermes_cli import backup_restore
    from hermes_cli.backup_keep_host import policy

    src, dst, tmp = homes
    profile = dst / "profiles/new"
    _write(src, "profiles/new/gateway.json", '{"platforms":{"telegram":{"enabled":true,"token":"legacy-token"}}}')
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    if failure == "archived":
        with zipfile.ZipFile(archive, "a") as zf:
            zf.writestr("profiles/new/config.yaml", "{}")
    rename, replace = os.replace, policy.atomic_replace

    def fail_journal(source, target, *args, **kwargs):
        if failure == "journal" and Path(target).suffix == ".zip" and Path(target).exists():
            raise OSError("cannot update journal")
        return rename(source, target, *args, **kwargs)

    def interrupt(source, target, *args, **kwargs):
        if failure == "generated" and target == profile / "config.yaml":
            raise OSError("cannot publish generated config")
        result = replace(source, target, *args, **kwargs)
        if failure in ("interrupt", "archived") and target == profile / "gateway.json":
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as m:
        states = _restart_probe(m, profile, tmp)
        m.setattr(os, "replace", fail_journal)
        m.setattr(policy, "atomic_replace", interrupt)
        m.setattr(backup_restore, "atomic_replace", interrupt)
        if failure in ("interrupt", "archived"):
            with pytest.raises(KeyboardInterrupt):
                _run(m, dst, archive, keep_host=True, messaging_off=True)
        else:
            assert _run(m, dst, archive, keep_host=True, messaging_off=True) == 1
    published = (profile / "gateway.json").exists()
    undo = _undo_point(dst)
    assert not (undo.parent / ".keep-host-profiles.json").exists()
    if retry:
        _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
        assert _fresh_telegram(profile, tmp) == (False, "legacy-token")
    _import(monkeypatch, dst, undo, keep_host=True)
    assert (states[0][0], published, profile.exists()) == (False, failure in ("interrupt", "archived"), False)
