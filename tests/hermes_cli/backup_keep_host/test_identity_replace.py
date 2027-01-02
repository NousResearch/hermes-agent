import pytest

from .helpers import (
    _backup,
    _fresh_telegram,
    _import,
    _ordered_config_backup,
    _run,
    _tree,
    _undo_point,
    _write,
)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("first,next_step", [
    *[(first, step) for first in ("config.yaml", ".env") for step in ("undo", "retry", "independent")],
    ("SOUL.md", "undo"), ("auth.json", "undo"), ("gateway.json", "undo"),
])
def test_undo_after_identity_replace(homes, monkeypatch, capsys, nested, first, next_step):
    from hermes_cli import backup_restore
    from hermes_cli.backup_keep_host import policy

    src, dst, tmp = homes
    if nested:
        dst = dst / "profiles/coder"
        _write(dst, "config.yaml", "display: {skin: mono}\n")
    profile = dst / "profiles/new"
    if first in ("config.yaml", ".env"):
        archive = _ordered_config_backup(monkeypatch, src, tmp, "profiles/new/.env",
                                         b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}", first == ".env")
    else:
        incoming = {"SOUL.md": "new", "auth.json": '{"providers":{"nous":{}}}',
                    "gateway.json": '{"platforms":{"telegram":{"enabled":true,"token":"legacy-token"}}}'}
        _write(src, f"profiles/new/{first}", incoming[first])
        archive = _backup(monkeypatch, src, tmp / "src.zip")
    identity = "config.yaml" if first == "gateway.json" else first
    replace = backup_restore.atomic_replace

    def interrupt_after_replace(source, target, *args, **kwargs):
        result = replace(source, target, *args, **kwargs)
        if target == profile / identity:
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as m:
        m.setattr(backup_restore, "atomic_replace", interrupt_after_replace)
        m.setattr(policy, "atomic_replace", interrupt_after_replace)
        with pytest.raises(KeyboardInterrupt):
            _run(m, dst, archive, keep_host=True, messaging_off=True)
    assert (profile / identity).is_file()
    undo = _undo_point(dst)
    independent = None
    if next_step == "retry":
        _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
        assert _fresh_telegram(profile, tmp) == (False, "dummy-token")
    elif next_step == "independent":
        import shutil
        shutil.rmtree(profile)
        _write(profile, first, "OTHER=independent\n" if first == ".env" else "display: {skin: independent}\n")
        _write(profile, "SOUL.md", "another agent")
        independent = _tree(profile)
    capsys.readouterr()
    _import(monkeypatch, dst, undo, keep_host=True)
    if independent is not None:
        assert _tree(profile) == independent
        assert "profile(s) new" in capsys.readouterr().out
    else:
        assert not profile.exists()
