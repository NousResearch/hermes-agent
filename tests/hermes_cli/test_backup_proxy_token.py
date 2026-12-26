"""Full backups leave the proxy caller token out, and import never recreates it.

``hermes proxy start`` publishes its token to ``proxy_token`` (staged as
``.proxy_token.<random>.tmp``) in each profile home. It is valid only for the proxy that
wrote it, and import writes restored files with the ordinary new-file mode, so neither name
may enter a backup or come back out of an older one.
"""
import os
import zipfile
from argparse import Namespace
from pathlib import Path

import pytest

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
# What the memory provider in the ``_external/`` rows declares: every folder they restore, the Hermes
# home included, so the token stays out even where a provider declares the folder holding it.
_DECLARED = (".honcho", ".hermes-notes", ".hermes")


def _touch(root: Path, rel: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("marker\n", encoding="utf-8")


def test_full_backup_leaves_the_proxy_token_and_its_staging_file_out(tmp_path):
    from hermes_cli.backup import _iter_backup_files

    root = tmp_path / "home"
    for rel in _TOKEN_PATHS + _KEPT:
        _touch(root, rel)

    # Compared case-folded: on a case-insensitive volume the walk returns each entry's first spelling.
    selected = {rel.as_posix().casefold() for _, rel in _iter_backup_files(root, tmp_path / "out.zip")}

    assert not selected & {rel.casefold() for rel in _TOKEN_PATHS}
    assert {rel.casefold() for rel in _KEPT} <= selected


def test_full_backup_leaves_the_proxy_token_out_of_an_active_provider_s_external_files(
        tmp_path, monkeypatch, install_memory_provider):
    """The active memory provider's declared files go into ``_external/``; where it declares the
    folder holding the Hermes home, the proxy tokens and their staging files there stay out."""
    from hermes_cli.backup import run_backup

    hermes_home = tmp_path / ".hermes"
    for rel in _TOKEN_PATHS + _KEPT:
        _touch(hermes_home, rel)
    install_memory_provider(hermes_home, ".hermes")
    (hermes_home / "config.yaml").write_text("memory:\n  provider: declaring\n")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    run_backup(Namespace(output=str(tmp_path / "out.zip")))

    with zipfile.ZipFile(tmp_path / "out.zip") as zf:
        external = {n.removeprefix("_external/.hermes/").casefold() for n in zf.namelist() if n.startswith("_external/")}
    assert not external & {rel.casefold() for rel in _TOKEN_PATHS}
    assert {rel.casefold() for rel in _KEPT} <= external


def _import(tmp_path, monkeypatch, members: dict[str, str], user_home: Path | None = None, *,
            active: str = ".hermes", damaged: str | None = None, install=None, declared: tuple[str, ...] = (),
            ) -> tuple[Path, int | None]:
    """Run a real ``hermes import`` of a ZIP holding ``members`` into ``<tmp>/<active>``, with
    ``user_home`` (default ``tmp_path``) as the user's home; the ``damaged`` member fails its CRC.
    ``install`` (the ``install_memory_provider`` fixture) installs a memory provider declaring the
    home-relative ``declared`` paths first. Return the Hermes home and the command's exit status."""
    import hermes_cli.gateway as gateway_mod
    from hermes_cli.backup import run_import

    monkeypatch.setattr(service_setup, "ensure_gateway_service", lambda **kw: False)
    monkeypatch.setattr(gateway_mod, "_is_service_running", lambda: False)
    hermes_home = tmp_path / active
    hermes_home.mkdir(parents=True)
    (hermes_home / "config.yaml").write_text("model: live\n")
    if install:
        install(hermes_home, *declared)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(Path, "home", lambda: user_home or tmp_path)
    zip_path = tmp_path / "backup.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:  # stored: a flipped data byte fails the CRC
        for name, content in members.items():
            zf.writestr(name, content)
    if damaged:
        with zipfile.ZipFile(zip_path) as zf:
            info = zf.getinfo(damaged)
        raw = bytearray(zip_path.read_bytes())
        raw[info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)] ^= 0xFF
        zip_path.write_bytes(bytes(raw))
    status = run_import(Namespace(zipfile=str(zip_path), force=True))
    return hermes_home, status


def test_import_of_an_older_backup_does_not_recreate_the_proxy_token(tmp_path, monkeypatch):
    members = {rel: "archived-proxy-token\n" for rel in _TOKEN_PATHS}
    members.update({"config.yaml": "model: restored\n", "notes.tmp": "user note\n",
                    "profiles/work/config.yaml": "model: work\n"})
    hermes_home, _ = _import(tmp_path, monkeypatch, members)

    assert (hermes_home / "config.yaml").read_text() == "model: restored\n"
    assert (hermes_home / "notes.tmp").read_text() == "user note\n"
    assert (hermes_home / "profiles/work/config.yaml").read_text() == "model: work\n"
    assert [rel for rel in _TOKEN_PATHS if (hermes_home / rel).exists()] == []


def test_skipped_members_do_not_require_an_idle_profile_for_import(tmp_path, monkeypatch):
    """An occupied profile only blocks a restore that would actually write to it."""
    from gateway.runtime_ownership import ProfileOwnership
    from hermes_cli import backup

    home = tmp_path / ".hermes"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(backup, "_revive_gateway_after_import", lambda *_: None)
    archive = tmp_path / "legacy.zip"
    args = Namespace(zipfile=str(archive), force=True)
    busy = home / "profiles/busy"
    owner = ProfileOwnership()
    owner.reserve([busy])
    try:
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("profiles/work/config.yaml", "model: restored\n")
            zf.writestr("profiles/busy/proxy_token", "old")
            zf.writestr("profiles/busy/gateway.lock", "old")
        assert backup.run_import(args) is None
        assert (home / "profiles/work/config.yaml").read_text() == "model: restored\n"
        assert not (busy / "proxy_token").exists()

        with zipfile.ZipFile(archive, "a") as zf:
            zf.writestr("profiles/busy/config.yaml", "model: forbidden\n")
        with pytest.raises(SystemExit) as error:
            backup.run_import(args)
        assert error.value.code == 1
        assert not (busy / "config.yaml").exists()
    finally:
        owner.close()


def test_import_never_restores_the_proxy_token_through_an_external_member(tmp_path, monkeypatch, install_memory_provider):
    """``_external/`` members restore relative to the user's home, which holds the Hermes home;
    one that lands on a profile's proxy token is skipped like the HERMES_HOME-relative members,
    even where an installed memory provider declares the folder holding it."""
    tokens = [".hermes/proxy_token", ".hermes/PROXY_TOKEN", ".hermes/profiles/work/.proxy_token.ab12cd.tmp",
              ".hermes/Profiles/work/Proxy_Token"]
    members = {f"_external/{rel}": "archived-proxy-token\n" for rel in tokens}
    members.update({"_external/.honcho/config.json": "{}\n", "_external/.hermes-notes/proxy_token": "user\n",
                    "config.yaml": "model: restored\n"})
    _, status = _import(tmp_path, monkeypatch, members, install=install_memory_provider, declared=_DECLARED)

    assert status is None
    assert (tmp_path / ".honcho/config.json").read_text() == "{}\n"
    assert (tmp_path / ".hermes-notes/proxy_token").read_text() == "user\n"  # outside the Hermes home
    assert [rel for rel in tokens if (tmp_path / rel).exists()] == []


def test_a_proxy_token_member_no_provider_declares_is_left_out_once_as_the_token(
        tmp_path, monkeypatch, install_memory_provider, capsys):
    """A token member outside every declared path is the proxy token first: left out without a
    warning, so it neither asks for the provider to be installed nor ends the import incomplete."""
    tokens = [".hermes/proxy_token", ".hermes/profiles/work/proxy_token"]
    members = {f"_external/{rel}": "archived-proxy-token\n" for rel in tokens}
    members.update({"_external/.honcho/config.json": "{}\n", "config.yaml": "model: restored\n"})
    hermes_home, status = _import(tmp_path, monkeypatch, members, install=install_memory_provider, declared=(".honcho",))

    out = capsys.readouterr().out
    assert status is None
    assert "_external/.hermes/" not in out and "declares" not in out
    assert (hermes_home / "config.yaml").read_text() == "model: restored\n"
    assert [rel for rel in tokens if (tmp_path / rel).exists()] == []


def test_an_external_member_reaching_the_hermes_home_by_another_spelling_is_still_skipped(
        tmp_path, monkeypatch, install_memory_provider):
    """On a case-insensitive POSIX volume ``~/.HERMES`` is the Hermes home, and ``resolve()`` may keep
    that spelling. Here the user's home is reached through a symlink alias whose spelling
    ``resolve()`` keeps, which gives the same shape on any host: the alias path is not textually
    under the Hermes home but is the same directory."""
    real_home, alias = tmp_path / "real", tmp_path / "alias"
    real_home.mkdir()
    alias.symlink_to(real_home, target_is_directory=True)
    real_resolve = Path.resolve

    def resolve(self, strict=False):  # keeps the alias spelling, as a case-insensitive volume keeps case
        return Path(os.path.abspath(self)) if str(self).startswith(str(alias)) else real_resolve(self, strict)

    monkeypatch.setattr(Path, "resolve", resolve)
    tokens = [".hermes/proxy_token", ".hermes/Profiles/work/proxy_token", ".hermes/profiles/work/.proxy_token.ab12cd.tmp"]
    members = {f"_external/{rel}": "archived-proxy-token\n" for rel in tokens}
    members.update({"_external/.honcho/config.json": "{}\n", "_external/.hermes-notes/proxy_token": "user\n",
                    "_external/.hermes/skills/x/proxy_token": "skill data\n", "config.yaml": "model: restored\n"})
    hermes_home, status = _import(real_home, monkeypatch, members, user_home=alias, install=install_memory_provider,
                                  declared=_DECLARED)

    assert status is None
    assert (real_home / ".honcho/config.json").read_text() == "{}\n"
    assert (real_home / ".hermes-notes/proxy_token").read_text() == "user\n"
    assert (hermes_home / "skills/x/proxy_token").read_text() == "skill data\n"
    assert [rel for rel in tokens if (real_home / rel).exists()] == []


def test_an_unresolvable_external_destination_is_reported_and_the_import_continues(
        tmp_path, monkeypatch, capsys, install_memory_provider):
    """A destination the proxy-token check cannot resolve is a per-member failure: reported in the
    warnings, never written, and the other members still restore."""
    real_resolve = Path.resolve

    def resolve(self, strict=False):
        if self.name == "locked":
            raise PermissionError(13, "Permission denied", str(self))
        return real_resolve(self, strict)

    monkeypatch.setattr(Path, "resolve", resolve)
    members = {"_external/.cache-x/locked/notes.json": "{}\n", "_external/.honcho/config.json": "{}\n",
               "config.yaml": "model: restored\n"}
    hermes_home, status = _import(tmp_path, monkeypatch, members, install=install_memory_provider, declared=_DECLARED)

    assert status == 1
    assert "_external/.cache-x/locked/notes.json: [Errno 13] Permission denied" in capsys.readouterr().out
    assert not (tmp_path / ".cache-x/locked/notes.json").exists()
    assert (tmp_path / ".honcho/config.json").read_text() == "{}\n"
    assert (hermes_home / "config.yaml").read_text() == "model: restored\n"


def test_a_damaged_external_proxy_token_member_does_not_block_the_restore(tmp_path, monkeypatch, install_memory_provider):
    """The integrity pre-flight checks only members the restore writes; an ``_external/`` member
    that lands on the proxy token is never written, so its damage cannot refuse the archive."""
    members = {"_external/.hermes/proxy_token": "archived-proxy-token\n", "_external/.honcho/config.json": "{}\n",
               "config.yaml": "model: restored\n"}
    hermes_home, status = _import(tmp_path, monkeypatch, members, damaged="_external/.hermes/proxy_token",
                                  install=install_memory_provider, declared=_DECLARED)

    assert status is None
    assert (hermes_home / "config.yaml").read_text() == "model: restored\n"
    assert (tmp_path / ".honcho/config.json").read_text() == "{}\n"
    assert not (hermes_home / "proxy_token").exists()


def test_a_damaged_external_member_the_restore_writes_still_blocks_it(tmp_path, monkeypatch, install_memory_provider):
    members = {"_external/.honcho/config.json": "{}\n", "config.yaml": "model: restored\n"}
    hermes_home, status = _import(tmp_path, monkeypatch, members, damaged="_external/.honcho/config.json",
                                  install=install_memory_provider, declared=_DECLARED)

    assert status == 1
    assert (hermes_home / "config.yaml").read_text() == "model: live\n"


def test_a_profile_import_leaves_the_installation_s_other_proxy_tokens_alone(tmp_path, monkeypatch, install_memory_provider):
    """``hermes -p work import`` restores into the work profile, but an ``_external/`` member can
    still name the default profile's (or another profile's) published token under the same root."""
    root = tmp_path / ".hermes"
    (root / "profiles/other").mkdir(parents=True)
    (root / "proxy_token").write_text("live-default-token\n")
    (root / "profiles/other/proxy_token").write_text("live-other-token\n")
    tokens = [".hermes/proxy_token", ".hermes/profiles/other/proxy_token", ".hermes/profiles/work/proxy_token"]
    members = {f"_external/{rel}": "archived-proxy-token\n" for rel in tokens}
    members.update({"config.yaml": "model: restored\n", "_external/.hermes/notes.txt": "user\n"})
    hermes_home, status = _import(tmp_path, monkeypatch, members, active=".hermes/profiles/work",
                                  install=install_memory_provider, declared=_DECLARED)

    assert status is None
    assert hermes_home == root / "profiles/work"
    assert (hermes_home / "config.yaml").read_text() == "model: restored\n"  # profile files restore where they did
    assert (root / "notes.txt").read_text() == "user\n"
    assert (root / "proxy_token").read_text() == "live-default-token\n"
    assert (root / "profiles/other/proxy_token").read_text() == "live-other-token\n"
    assert not (hermes_home / "proxy_token").exists()
