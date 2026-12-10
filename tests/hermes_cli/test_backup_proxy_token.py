"""Full backups leave the proxy caller token out, and import never recreates it.

``hermes proxy start`` publishes its token to ``proxy_token`` (staged as
``.proxy_token.<random>.tmp``) in each profile home. It is valid only for the proxy that
wrote it, and import writes restored files with the ordinary new-file mode, so neither name
may enter a backup or come back out of an older one.
"""
import zipfile
from argparse import Namespace
from pathlib import Path

import hermes_cli.gateway_setup_service as service_setup

_TOKEN_PATHS = [
    "proxy_token", ".proxy_token.k2v9x1aq.tmp",
    "profiles/work/proxy_token", "profiles/work/.proxy_token.zz81mmqe.tmp",
    # On a case-insensitive filesystem these spell the same entries.
    "PROXY_TOKEN", ".PROXY_TOKEN.x.TMP", "Profiles/work/Proxy_Token", "profiles/Work/PROXY_TOKEN",
]
# Same names below a root, and unrelated .tmp files, are user data.
_KEPT = ["config.yaml", "notes.tmp", "profiles/work/notes.tmp", "skills/mine/proxy_token", "skills/x/PROXY_TOKEN",
         "Profiles/work/skills/x/proxy_token", ".proxy_token.notes", "profiles/work/config.yaml"]


def _touch(root: Path, rel: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("marker\n", encoding="utf-8")


def test_full_backup_leaves_the_proxy_token_and_its_staging_file_out(tmp_path):
    from hermes_cli.backup import _iter_backup_files

    root = tmp_path / "home"
    for rel in _TOKEN_PATHS + _KEPT:
        _touch(root, rel)

    selected = {rel.as_posix() for _, rel in _iter_backup_files(root, tmp_path / "out.zip")}

    assert not selected & set(_TOKEN_PATHS)
    assert set(_KEPT) <= selected


def test_import_of_an_older_backup_does_not_recreate_the_proxy_token(tmp_path, monkeypatch):
    import hermes_cli.gateway as gateway_mod
    from hermes_cli.backup import run_import

    monkeypatch.setattr(service_setup, "ensure_gateway_service", lambda **kw: False)
    monkeypatch.setattr(gateway_mod, "_is_service_running", lambda: False)
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text("model: live\n")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    zip_path = tmp_path / "backup.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for rel in _TOKEN_PATHS:
            zf.writestr(rel, "archived-proxy-token\n")
        zf.writestr("config.yaml", "model: restored\n")
        zf.writestr("notes.tmp", "user note\n")
        zf.writestr("profiles/work/config.yaml", "model: work\n")

    run_import(Namespace(zipfile=str(zip_path), force=True))

    assert (hermes_home / "config.yaml").read_text() == "model: restored\n"
    assert (hermes_home / "notes.tmp").read_text() == "user note\n"
    assert (hermes_home / "profiles/work/config.yaml").read_text() == "model: work\n"
    assert [rel for rel in _TOKEN_PATHS if (hermes_home / rel).exists()] == []
