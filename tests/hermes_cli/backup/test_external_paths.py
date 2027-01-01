"""``_external/`` archive members: memory-provider state outside HERMES_HOME, captured from the
provider's ``backup_paths()`` and restored to its home-relative location."""

import zipfile
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_cli.gateway_setup_service as service_setup


def _raise():
    raise RuntimeError("provider failed")


def _provider_source(install_memory_provider, tmp_path: Path, *declared: str) -> str:
    """The ``__init__.py`` of a memory provider declaring ``declared`` (home-relative), as an archive
    carries it."""
    plugin = install_memory_provider(tmp_path / "provider-src" / "_".join(declared), *declared)
    return (plugin / "__init__.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("declare, expected, warns", [
    (lambda h: [str(h / ".store")], [".store"], False),
    (lambda h: (h / ".store", str(h / ".other")), [".other", ".store"], False),
    (lambda h: [str(h), "~", str(h / ".store")], [".store"], False),  # all of home is never a provider's path
    (lambda h: [str(h.parent / "elsewhere"), ".relative"], [], False),
    (lambda h: str(h / ".store"), [], True),
    (lambda h: {str(h / ".store"): True}, [], True),
    (lambda h: [str(h / ".store"), 5], [], True),
    (lambda h: [str(h / ".store"), None], [], True),
    (lambda h: _raise(), [], True),
], ids=["list", "tuple-of-pathlike", "home-itself", "outside-or-relative", "scalar-string", "mapping",
        "mixed-entries", "none-entry", "raises"])
def test_a_providers_declared_paths_count_only_when_its_whole_declaration_is_valid(
        tmp_path, monkeypatch, caplog, declare, expected, warns):
    """``backup_paths()`` must be an iterable of paths; anything else, or one bad entry, makes that
    provider declare nothing (with a warning) while other providers still count."""
    from hermes_cli.backup_restore import external_restore_roots
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("HOME", str(home))
    providers = {"fixture": SimpleNamespace(backup_paths=lambda: declare(home)),
                 "steady": SimpleNamespace(backup_paths=lambda: [str(home / ".steady")])}
    monkeypatch.setattr("plugins.memory.list_memory_provider_names", lambda: list(providers))
    monkeypatch.setattr("plugins.memory.load_memory_provider", lambda name, **kw: providers[name])

    roots = external_restore_roots(True).roots

    assert sorted(r.relative_to(home.resolve()).as_posix() for r in roots) == sorted([*expected, ".steady"])
    assert ("'fixture'" in caplog.text) == warns


@pytest.fixture(autouse=True)
def _no_real_gateway_service(monkeypatch):
    """run_import() may start an existing gateway service post-restore; tests must never touch the
    host's systemd/launchd."""
    import hermes_cli.gateway as gateway_mod

    monkeypatch.setattr(service_setup, "ensure_gateway_service", lambda **kw: False)
    monkeypatch.setattr(gateway_mod, "_is_service_running", lambda: False)


# ---------------------------------------------------------------------------
# Memory-provider external paths (~/.honcho, ~/.hindsight, ...) — captured via
# MemoryProvider.backup_paths() and restored to their original home-relative
# location, NOT under HERMES_HOME. (backup/import cycle data-loss fix)
# ---------------------------------------------------------------------------

class TestMemoryProviderExternalPaths:
    def _make_min_tree(self, hermes_home: Path) -> None:
        hermes_home.mkdir(parents=True, exist_ok=True)
        (hermes_home / "config.yaml").write_text("model:\n  provider: openrouter\n")
        (hermes_home / ".env").write_text("OPENROUTER_API_KEY=sk-test\n")
        (hermes_home / "state.db").write_bytes(b"x")


    def test_backup_skips_external_paths_outside_home(self, tmp_path, monkeypatch):
        """A declared path outside the home dir is not portable and must be
        skipped, never archived."""
        hermes_home = tmp_path / ".hermes"
        self._make_min_tree(hermes_home)
        outside = tmp_path.parent / "outside-home-secret"
        outside.mkdir(exist_ok=True)
        (outside / "leak.json").write_text('{"secret":1}')

        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        import hermes_cli.backup as backup_mod
        monkeypatch.setattr(
            backup_mod, "_collect_memory_provider_external_paths", lambda: [outside]
        )

        out_zip = tmp_path / "backup.zip"
        backup_mod.run_backup(Namespace(output=str(out_zip)))

        with zipfile.ZipFile(out_zip) as zf:
            names = set(zf.namelist())
        assert not any(n.startswith("_external/") for n in names)
        assert not any("leak.json" in n for n in names)
        (outside / "leak.json").unlink()
        outside.rmdir()

    def test_import_restores_external_to_home_relative_location(self, tmp_path, monkeypatch, install_memory_provider):
        """_external/ members restore to ~/<relpath>, not under HERMES_HOME,
        and credential-shaped files get 0600."""
        dst_home = tmp_path / "dst"
        dst_home.mkdir()
        hermes_home = dst_home / ".hermes"
        hermes_home.mkdir()
        install_memory_provider(hermes_home, ".honcho")

        zip_path = tmp_path / "backup.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("config.yaml", "model: {}\n")
            zf.writestr(".env", "X=1\n")
            zf.writestr("state.db", "")
            zf.writestr("_external/.honcho/config.json", '{"peer":"bob"}')

        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        monkeypatch.setattr(Path, "home", lambda: dst_home)

        from hermes_cli.backup import run_import
        run_import(Namespace(zipfile=str(zip_path), force=True))

        restored = dst_home / ".honcho" / "config.json"
        assert restored.exists()
        assert restored.read_text() == '{"peer":"bob"}'
        # Credential-shaped file tightened.
        assert (restored.stat().st_mode & 0o777) == 0o600
        # External state did NOT leak into HERMES_HOME.
        assert not (hermes_home / "_external").exists()

    @pytest.mark.platforms("posix")
    def test_import_restores_external_members_only_under_declared_paths(
            self, tmp_path, monkeypatch, capsys, install_memory_provider):
        """An `_external/` member outside every installed provider's backup_paths() is not written
        and is reported; the declared ones and the rest of the backup still restore."""
        dst_home = tmp_path / "dst"
        hermes_home = dst_home / ".hermes"
        hermes_home.mkdir(parents=True)
        install_memory_provider(hermes_home, ".memstore")
        notes = dst_home / "notes.txt"
        notes.write_text("mine\n")
        outside = tmp_path / "outside"
        outside.mkdir()
        (dst_home / ".memstore").mkdir()
        (dst_home / ".memstore" / "linked").symlink_to(outside)

        zip_path = tmp_path / "backup.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("config.yaml", "model: restored\n")
            zf.writestr("_external/.memstore/peer.json", '{"peer":"bob"}')
            zf.writestr("_external/notes.txt", "from the archive\n")
            zf.writestr("_external/.memstore-other/x.json", "{}")  # a sibling name, not a child
            zf.writestr("_external/.memstore/../notes.txt", "from the archive\n")
            zf.writestr("_external/.memstore/linked/x.json", "{}")  # resolves outside the home

        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        monkeypatch.setattr(Path, "home", lambda: dst_home)

        from hermes_cli.backup import run_import
        assert run_import(Namespace(zipfile=str(zip_path), force=True)) == 1

        assert notes.read_text() == "mine\n"
        assert not (dst_home / ".memstore-other").exists() and list(outside.iterdir()) == []
        assert (dst_home / ".memstore" / "peer.json").read_text() == '{"peer":"bob"}'
        assert (hermes_home / "config.yaml").read_text() == "model: restored\n"
        out = capsys.readouterr().out
        assert "_external/notes.txt: no installed memory provider declares this path" in out
        assert "_external/.memstore-other/x.json: no installed memory provider declares" in out
        assert "_external/.memstore/../notes.txt: path traversal blocked" in out
        assert "_external/.memstore/linked/x.json: path traversal blocked" in out

    def test_fresh_machine_restores_provider_files_when_the_import_is_re_run(
            self, tmp_path, monkeypatch, capsys, install_memory_provider):
        """On a machine without the backup's memory provider, the first import installs the provider
        from the backup without running it and reports its outside files; re-running the import
        restores them."""
        src_home, dst_home = tmp_path / "src", tmp_path / "dst"
        src_hermes, dst_hermes = src_home / ".hermes", dst_home / ".hermes"
        self._make_min_tree(src_hermes)
        (src_hermes / "config.yaml").write_text("memory:\n  provider: declaring\n")
        store = src_home / ".memstore"
        store.mkdir()
        (store / "peer.json").write_text('{"peer":"bob"}')
        monkeypatch.setattr(Path, "home", lambda: src_home)
        plugin = install_memory_provider(src_hermes, ".memstore")
        with (plugin / "__init__.py").open("a", encoding="utf-8") as init:
            init.write('\n(Path.home() / "provider-ran.marker").touch()\n')
        ran = dst_home / "provider-ran.marker"
        monkeypatch.setenv("HERMES_HOME", str(src_hermes))
        zip_path = tmp_path / "backup.zip"

        import hermes_cli.backup as backup_mod
        backup_mod.run_backup(Namespace(output=str(zip_path)))
        with zipfile.ZipFile(zip_path) as zf:
            assert "_external/.memstore/peer.json" in zf.namelist()

        dst_hermes.mkdir(parents=True)
        monkeypatch.setattr(Path, "home", lambda: dst_home)
        monkeypatch.setenv("HERMES_HOME", str(dst_hermes))
        revived = []
        monkeypatch.setattr(backup_mod, "_revive_gateway_after_import", revived.append)
        restored = dst_home / ".memstore" / "peer.json"
        assert backup_mod.run_import(Namespace(zipfile=str(zip_path), force=True)) == 1
        assert not restored.exists()
        assert not ran.exists()  # the plugin this import installed was not loaded by it
        out = capsys.readouterr().out
        assert ("_external/.memstore/peer.json: left out because no memory provider installed when this import "
                "started declares this path; this import installed memory provider plugin 'declaring', so running "
                "the same import again may restore this file") in out
        assert "install the provider" not in out
        assert out.splitlines()[-2:] == [f"  hermes -p default import --force -- {zip_path}",
                                         "Run the same import again; it may restore them."]
        assert revived == []  # a gateway started now would refuse the run that restores the rest
        assert "The gateway service was not started" in out

        assert backup_mod.run_import(Namespace(zipfile=str(zip_path), force=True)) is None
        assert restored.read_text() == '{"peer":"bob"}'
        assert revived == [dst_hermes]

    def test_a_file_archived_twice_is_one_file_the_second_run_restores(
            self, tmp_path, monkeypatch, capsys, install_memory_provider):
        """A provider declaring a folder and a file in it gets that file archived twice by a real
        backup. On a new machine it is one left-out file, so the import closes with the plain re-run
        line (no other failure invented) and the second run restores it."""
        src_home, dst_home = tmp_path / "src", tmp_path / "dst"
        src_hermes, dst_hermes = src_home / ".hermes", dst_home / ".hermes"
        self._make_min_tree(src_hermes)
        (src_hermes / "config.yaml").write_text("memory:\n  provider: declaring\n")
        (src_home / ".memstore").mkdir()
        (src_home / ".memstore" / "peer.json").write_text('{"peer":"bob"}')
        monkeypatch.setattr(Path, "home", lambda: src_home)
        install_memory_provider(src_hermes, ".memstore", ".memstore/peer.json")
        monkeypatch.setenv("HERMES_HOME", str(src_hermes))
        zip_path = tmp_path / "backup.zip"

        import hermes_cli.backup as backup_mod
        backup_mod.run_backup(Namespace(output=str(zip_path)))
        dst_hermes.mkdir(parents=True)
        monkeypatch.setattr(Path, "home", lambda: dst_home)
        monkeypatch.setenv("HERMES_HOME", str(dst_hermes))
        monkeypatch.setattr(backup_mod, "_revive_gateway_after_import", lambda _home: None)
        capsys.readouterr()

        assert backup_mod.run_import(Namespace(zipfile=str(zip_path), force=True)) == 1
        out = capsys.readouterr().out
        assert "Import incomplete: 1 file(s) were not restored" in out
        assert out.splitlines()[-1] == "Run the same import again; it may restore them."
        assert backup_mod.run_import(Namespace(zipfile=str(zip_path), force=True)) is None
        assert (dst_home / ".memstore" / "peer.json").read_text() == '{"peer":"bob"}'

    def test_a_name_archived_twice_keeps_the_bytes_of_its_last_copy(self, tmp_path, monkeypatch, install_memory_provider):
        """Dropping repeated names keeps each at its last place, so a spelling of the same file between
        its two copies still loses to the last copy, as when every copy was written in archive order."""
        import warnings
        dst_home = tmp_path / "dst"
        hermes_home = dst_home / ".hermes"
        hermes_home.mkdir(parents=True)
        install_memory_provider(hermes_home, ".memstore")
        zip_path = tmp_path / "backup.zip"
        with warnings.catch_warnings(), zipfile.ZipFile(zip_path, "w") as zf:
            warnings.simplefilter("ignore")  # zipfile warns on the repeated name
            zf.writestr("config.yaml", "model: {}\n")
            for name, text in (("peer.json", "first"), ("./peer.json", "between"), ("peer.json", "last")):
                zf.writestr(f"_external/.memstore/{name}", text)
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        monkeypatch.setattr(Path, "home", lambda: dst_home)

        from hermes_cli.backup import run_import
        assert run_import(Namespace(zipfile=str(zip_path), force=True)) is None
        assert (dst_home / ".memstore" / "peer.json").read_text() == "last"

    def test_a_skipped_file_names_the_memory_provider_plugins_this_import_installed(
            self, tmp_path, monkeypatch, capsys, install_memory_provider):
        """Files no provider installed at the start declares name the memory provider plugin folders
        the import added. Other plugins, and providers installed before the import (even when the
        archive brings a new copy of them), are not named."""
        dst_home = tmp_path / "dst"
        hermes_home = dst_home / ".hermes"
        hermes_home.mkdir(parents=True)
        install_memory_provider(hermes_home, ".zeta-store", name="zeta")
        zip_path = tmp_path / "backup.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("config.yaml", "memory:\n  provider: honcho\n")
            zf.writestr("plugins/honcho/__init__.py", _provider_source(install_memory_provider, tmp_path, ".honcho"))
            zf.writestr("plugins/zeta/__init__.py", _provider_source(install_memory_provider, tmp_path, ".misc"))
            zf.writestr("plugins/tools_only/__init__.py", "def register(ctx):\n    pass\n")
            zf.writestr("_external/.honcho/config.json", "{}")
            zf.writestr("_external/.misc/b.json", "{}")
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        monkeypatch.setattr(Path, "home", lambda: dst_home)

        from hermes_cli.backup import run_import
        assert run_import(Namespace(zipfile=str(zip_path), force=True)) == 1

        out = capsys.readouterr().out
        for member in ("_external/.honcho/config.json", "_external/.misc/b.json"):
            assert (f"{member}: left out because no memory provider installed when this import started declares "
                    "this path; this import installed memory provider plugin 'honcho', so running the same "
                    "import again may restore this file") in out
        assert "tools_only" not in out and "'zeta'" not in out
        assert "running the same import again may restore 2 of them" in out
        assert not (dst_home / ".honcho").exists()

    @pytest.mark.parametrize("declared, member", [
        (".memstore", "_external/.other/peer.json"),
        (None, "_external/.mem/peer.json"),
    ], ids=["a-path-it-does-not-declare", "a-provider-declaring-nothing"])
    def test_a_second_run_that_restores_nothing_more_starts_the_gateway(
            self, tmp_path, monkeypatch, capsys, install_memory_provider, declared, member):
        """When the memory provider plugin an import brings turns out not to declare the left-out
        file, the second run reports it as not restored and starts the gateway service as usual."""
        import hermes_cli.backup as backup_mod
        dst_home = tmp_path / "dst"
        hermes_home = dst_home / ".hermes"
        hermes_home.mkdir(parents=True)
        source = (_provider_source(install_memory_provider, tmp_path, declared) if declared
                  else "from agent.memory_provider import MemoryProvider\n")
        zip_path = tmp_path / "backup.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("config.yaml", "memory:\n  provider: mem\n")
            zf.writestr("plugins/mem/__init__.py", source)
            zf.writestr(member, "{}")
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        monkeypatch.setattr(Path, "home", lambda: dst_home)
        revived = []
        monkeypatch.setattr(backup_mod, "_revive_gateway_after_import", revived.append)

        assert backup_mod.run_import(Namespace(zipfile=str(zip_path), force=True)) == 1
        assert revived == [] and "running the same import again may restore" in capsys.readouterr().out

        assert backup_mod.run_import(Namespace(zipfile=str(zip_path), force=True)) == 1

        out = capsys.readouterr().out
        assert revived == [hermes_home]
        assert f"{member}: no installed memory provider declares this path" in out
        assert "may restore" not in out

    def test_a_damaged_plugin_is_refused_by_the_integrity_check_before_anything_is_restored(
            self, tmp_path, monkeypatch, capsys):
        """A plugin member that fails to decompress is reported by the integrity check, also when the
        archive holds `_external/` members no installed provider declares."""
        import lzma
        dst_home = tmp_path / "dst"
        hermes_home = dst_home / ".hermes"
        hermes_home.mkdir(parents=True)
        zip_path = tmp_path / "backup.zip"
        source = "from agent.memory_provider import MemoryProvider\n" + "x = 1\n" * 4000
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_LZMA) as zf:
            zf.writestr("config.yaml", "model: restored\n")
            zf.writestr("plugins/mem/__init__.py", source)
            zf.writestr("_external/.mem/peer.json", "{}")
        with zipfile.ZipFile(zip_path) as zf:
            info = zf.getinfo("plugins/mem/__init__.py")
        raw = bytearray(zip_path.read_bytes())
        start = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
        raw[start + 9:start + info.compress_size] = b"\xff" * (info.compress_size - 9)  # past the LZMA header
        zip_path.write_bytes(bytes(raw))
        with zipfile.ZipFile(zip_path) as zf, zf.open("plugins/mem/__init__.py") as handle, \
                pytest.raises(lzma.LZMAError):
            handle.read(8192)
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        monkeypatch.setattr(Path, "home", lambda: dst_home)

        from hermes_cli.backup import run_import
        assert run_import(Namespace(zipfile=str(zip_path), force=True)) == 1

        assert "backup archive is damaged" in capsys.readouterr().out
        assert not (hermes_home / "config.yaml").exists()

    @pytest.mark.platforms("posix")
    def test_external_members_are_judged_at_the_folder_they_are_written_to(
            self, tmp_path, monkeypatch, capsys, install_memory_provider):
        """A folder link inside a declared path that leads elsewhere in the home does not carry the
        restore there; a declared path that is itself a link still restores through it."""
        dst_home = tmp_path / "dst"
        hermes_home = dst_home / ".hermes"
        hermes_home.mkdir(parents=True)
        install_memory_provider(hermes_home, ".memstore", ".linkedstore")
        notes = dst_home / "notes"
        notes.mkdir()
        (dst_home / ".memstore").mkdir()
        (dst_home / ".memstore" / "elsewhere").symlink_to(notes)
        real_store = dst_home / "dotfiles" / "store"
        real_store.mkdir(parents=True)
        (dst_home / ".linkedstore").symlink_to(real_store)

        zip_path = tmp_path / "backup.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("config.yaml", "model: restored\n")
            zf.writestr("_external/.memstore/elsewhere/marker.txt", "marker\n")
            zf.writestr("_external/.linkedstore/peer.json", '{"peer":"bob"}')

        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        monkeypatch.setattr(Path, "home", lambda: dst_home)

        from hermes_cli.backup import run_import
        assert run_import(Namespace(zipfile=str(zip_path), force=True)) == 1

        assert list(notes.iterdir()) == []
        assert (real_store / "peer.json").read_text() == '{"peer":"bob"}'
        assert (dst_home / ".linkedstore").is_symlink()
        out = capsys.readouterr().out
        assert "_external/.memstore/elsewhere/marker.txt: no installed memory provider declares" in out

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("linked_first", [True, False], ids=["refused-then-real", "planned-then-linked"])
    def test_the_writer_restores_only_what_the_check_before_the_import_planned(
            self, tmp_path, monkeypatch, capsys, install_memory_provider, linked_first):
        """A member refused before the import started stays refused even if its folder becomes one a
        provider declares; a planned member whose folder becomes a link elsewhere is refused."""
        import hermes_cli.backup as backup_mod
        dst_home = tmp_path / "dst"
        hermes_home = dst_home / ".hermes"
        hermes_home.mkdir(parents=True)
        install_memory_provider(hermes_home, ".memstore")
        notes = dst_home / "notes"
        notes.mkdir()
        sub = dst_home / ".memstore" / "sub"
        sub.parent.mkdir()

        def make_sub(linked: bool) -> None:
            if sub.is_symlink():
                sub.unlink()
            elif sub.exists():
                sub.rmdir()
            if linked:
                sub.symlink_to(notes)
            else:
                sub.mkdir()
        make_sub(linked_first)
        check = backup_mod._find_corrupt_members

        def check_then_change_folder(zf, members):  # runs after the plan, before the first write
            make_sub(not linked_first)
            return check(zf, members)
        monkeypatch.setattr(backup_mod, "_find_corrupt_members", check_then_change_folder)

        zip_path = tmp_path / "backup.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("config.yaml", "model: restored\n")
            zf.writestr("_external/.memstore/sub/x.json", "{}")
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        monkeypatch.setattr(Path, "home", lambda: dst_home)

        assert backup_mod.run_import(Namespace(zipfile=str(zip_path), force=True)) == 1

        assert not (sub / "x.json").exists() and list(notes.iterdir()) == []
        assert (hermes_home / "config.yaml").read_text() == "model: restored\n"
        assert "_external/.memstore/sub/x.json: " in capsys.readouterr().out

    def test_a_damaged_member_the_import_does_not_restore_does_not_block_it(
            self, tmp_path, monkeypatch, capsys):
        """The integrity check covers what the import writes: a damaged `_external/` member that no
        installed provider declares is reported as not restored, and the rest is restored."""
        dst_home = tmp_path / "dst"
        hermes_home = dst_home / ".hermes"
        hermes_home.mkdir(parents=True)
        zip_path = tmp_path / "backup.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
            zf.writestr("config.yaml", "model: restored\n")
            zf.writestr("_external/notes.txt", "from the archive\n")
        with zipfile.ZipFile(zip_path) as zf:
            info = zf.getinfo("_external/notes.txt")
        raw = bytearray(zip_path.read_bytes())
        raw[info.header_offset + 30 + len(info.filename) + len(info.extra)] ^= 0xFF  # CRC no longer matches
        zip_path.write_bytes(bytes(raw))

        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        monkeypatch.setattr(Path, "home", lambda: dst_home)

        from hermes_cli.backup import run_import
        assert run_import(Namespace(zipfile=str(zip_path), force=True)) == 1

        assert (hermes_home / "config.yaml").read_text() == "model: restored\n"
        assert not (dst_home / "notes.txt").exists()
        out = capsys.readouterr().out
        assert "damaged" not in out
        assert "_external/notes.txt: no installed memory provider declares" in out

    def _run_twice_archive(self, tmp_path: Path, install_memory_provider, name: str) -> Path:
        """An archive whose memory provider arrives with it, so the import asks to be run again."""
        zip_path = tmp_path / name
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("config.yaml", "memory:\n  provider: mem\n")
            zf.writestr("plugins/mem/__init__.py", _provider_source(install_memory_provider, tmp_path, ".memstore"))
            zf.writestr("_external/.memstore/peer.json", "{}")
        return zip_path

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("home_rel, profile, force", [
        (".hermes", "default", ["--force"]), (".hermes/profiles/custom", "custom", ["--force"]),
        (".hermes/profiles/custom", "custom", [])],
        ids=["default-home", "a-profile-named-custom", "a-profile-replaced-by-the-default-one"])
    def test_the_printed_command_repeats_the_import_into_the_same_home(
            self, tmp_path, monkeypatch, capsys, install_memory_provider, home_rel, profile, force):
        """The command an import that must run again prints names the home it restored into (also the
        default one, which a saved profile choice would otherwise replace), its flags, and the
        archive by absolute path after ``--``, even when the archive's name looks like an option.
        ``--force`` is left out where the import refuses it: that run asks again, like this one (#181408)."""
        import shlex

        from hermes_cli._parser import scan_profile_flag
        from hermes_cli.backup import run_import
        dst_home = tmp_path / "dst"
        hermes_home = dst_home / home_rel
        hermes_home.mkdir(parents=True)
        (dst_home / ".hermes" / "config.yaml").write_text("model: {}\n")
        zip_path = self._run_twice_archive(tmp_path, install_memory_provider, "--profile=work.zip")
        if not force:
            with zipfile.ZipFile(zip_path, "a") as zf:
                zf.writestr("profiles/work/config.yaml", "{}\n")
            monkeypatch.setattr("builtins.input", lambda _question: "y")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        monkeypatch.setattr(Path, "home", lambda: dst_home)

        assert run_import(Namespace(zipfile="--profile=work.zip", force=bool(force), keep_host=False)) == 1

        argv = shlex.split(capsys.readouterr().out.splitlines()[-2])
        assert argv == ["hermes", "-p", profile, "import", *force, "--", str(tmp_path.resolve() / "--profile=work.zip")]
        assert scan_profile_flag(argv[1:])[0] == profile

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("home_rel", ["custom root", "custom root/profiles/work"], ids=["root", "its-profile"])
    def test_a_home_under_a_custom_root_gets_the_instruction_not_a_profile_command(
            self, tmp_path, monkeypatch, capsys, install_memory_provider, home_rel):
        """A home under a root set by HERMES_HOME is not reached by ``-p <profile>`` from a shell
        without that variable, so the import prints the instruction and the archive path instead."""
        from hermes_cli.backup import run_import
        dst_home = tmp_path / "dst"
        (dst_home / ".hermes").mkdir(parents=True)
        hermes_home = tmp_path / home_rel
        hermes_home.mkdir(parents=True)
        (tmp_path / "custom root" / "config.yaml").write_text("model: {}\n")
        zip_path = self._run_twice_archive(tmp_path, install_memory_provider, "backup.zip")
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        monkeypatch.setattr(Path, "home", lambda: dst_home)

        assert run_import(Namespace(zipfile=str(zip_path), force=True)) == 1

        out = capsys.readouterr().out
        assert "hermes -p" not in out
        assert out.splitlines()[-3:] == [
            "  the same `hermes import` command again, adding --force; the archive:",
            f"  {zip_path}", "Run the same import again; it may restore them."]

    @pytest.mark.platforms("posix")
    def test_archive_text_is_shown_on_one_line_with_its_hidden_characters_escaped(
            self, tmp_path, monkeypatch, capsys, install_memory_provider):
        """Member names, plugin folder names and the archive path come from outside: printed, their
        tabs, line breaks, terminal controls and text-direction overrides show as escapes, and an
        archive path holding any is not printed as a command to paste."""
        from hermes_cli.backup import run_import
        dst_home = tmp_path / "dst"
        hermes_home = dst_home / ".hermes"
        hermes_home.mkdir(parents=True)
        zip_path = self._run_twice_archive(tmp_path, install_memory_provider, "back\tup\u202e.zip")
        with zipfile.ZipFile(zip_path, "a") as zf:
            zf.writestr("plugins/m\x1b[2Jem/__init__.py", "from agent.memory_provider import MemoryProvider\n")
            zf.writestr("_external/.other/a\tb\x1b[2J\u202ec\x85.json", "{}")
            zf.writestr("_external/a/../../b.json", "{}")
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        monkeypatch.setattr(Path, "home", lambda: dst_home)

        assert run_import(Namespace(zipfile=str(zip_path), force=True)) == 1

        out = capsys.readouterr().out
        assert not any(ch in out for ch in "\t\x1b\u202e\x85")
        assert ("_external/.other/a\\tb\\x1b[2J\\u202ec\\x85.json: left out because no memory provider installed "
                "when this import started declares this path; this import installed memory provider plugins "
                "'m\\x1b[2Jem', 'mem'") in out
        assert out.splitlines()[-3:] == [
            "  the same `hermes import` command again, adding --force; the archive:",
            f"  {tmp_path.resolve()}/back\\tup\\u202e.zip",
            "Fix the cause for the other 1, then run the same import again; it may restore the 2 left out for now."]
