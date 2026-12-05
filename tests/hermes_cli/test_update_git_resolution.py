"""Direct tests for the updater's git resolution (#66416).

``hermes update`` used to spawn a bare ``"git"`` and rely on PATH, so updates
launched from GUI contexts (macOS desktop hand-off, launchd) whose PATH omits every
git location died with ``spawn ENOENT`` before the first fetch. ``_base_git_cmd``
now resolves the binary: PATH first, then the platform's usual install locations,
every candidate validated against macOS's uninstalled CLT stub, and a clean
refusal when nothing usable exists.

These tests cover the resolver directly — the first PR that attempted this fix
(#66427) only ever mocked ``_resolve_git_cmd()`` in the existing suites, which is
exactly the gap its review flagged — plus the ``_base_git_cmd`` shapes, including
that Windows appends ``-c windows.appendAtomically=false`` exactly once.
"""

import pytest


def _usable(executable, env=None, **_kwargs):
    return bool(executable)


class TestResolveUpdateGit:
    def test_git_on_path_wins(self, monkeypatch):
        from hermes_cli import update_cmd_git

        monkeypatch.setattr("shutil.which", lambda name: "/opt/custom/git")
        monkeypatch.setattr("hermes_platform.resolver.git.is_usable_git_executable", _usable)
        assert update_cmd_git._resolve_update_git(platform="linux") == "/opt/custom/git"

    def test_darwin_clt_stub_on_path_is_refused_for_a_real_candidate(self, tmp_path, monkeypatch):
        from hermes_cli import update_cmd_git

        real = tmp_path / "opt" / "homebrew" / "bin" / "git"
        real.parent.mkdir(parents=True)
        real.write_bytes(b"")
        monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/git")
        monkeypatch.setattr(
            "hermes_platform.resolver.git.is_usable_git_executable",
            lambda executable, env=None, **_k: executable != "/usr/bin/git",
        )
        monkeypatch.setattr(
            update_cmd_git, "_update_git_candidates", lambda platform=None: ["/usr/bin/git", str(real)]
        )
        assert update_cmd_git._resolve_update_git(platform="darwin") == str(real)

    def test_missing_path_falls_back_to_absolute_locations(self, tmp_path, monkeypatch):
        from hermes_cli import update_cmd_git

        git = tmp_path / "usr" / "bin" / "git"
        git.parent.mkdir(parents=True)
        git.write_bytes(b"")
        monkeypatch.setattr("shutil.which", lambda name: None)
        monkeypatch.setattr("hermes_platform.resolver.git.is_usable_git_executable", _usable)
        monkeypatch.setattr(update_cmd_git, "_update_git_candidates", lambda platform=None: [str(git)])
        assert update_cmd_git._resolve_update_git(platform="linux") == str(git)

    def test_windows_falls_back_to_program_files(self, tmp_path, monkeypatch):
        from hermes_cli import update_cmd_git

        program_files = tmp_path / "ProgramFiles"
        git = program_files / "Git" / "cmd" / "git.exe"
        git.parent.mkdir(parents=True)
        git.write_bytes(b"")
        monkeypatch.setattr("shutil.which", lambda name: None)
        monkeypatch.setattr("hermes_platform.resolver.git.is_usable_git_executable", _usable)
        monkeypatch.setenv("ProgramFiles", str(program_files))
        monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "ProgramFiles-x86"))
        monkeypatch.delenv("LOCALAPPDATA", raising=False)
        assert update_cmd_git._resolve_update_git(platform="win32") == str(git)

    def test_windows_candidate_roots_mirror_plugins_cmd(self, tmp_path, monkeypatch):
        from hermes_cli import update_cmd_git

        monkeypatch.setenv("ProgramFiles", str(tmp_path / "pf"))
        monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "pf86"))
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
        assert update_cmd_git._update_git_candidates("win32") == [
            str(tmp_path / "pf" / "Git" / "cmd" / "git.exe"),
            str(tmp_path / "pf" / "Git" / "bin" / "git.exe"),
            str(tmp_path / "pf86" / "Git" / "cmd" / "git.exe"),
            str(tmp_path / "pf86" / "Git" / "bin" / "git.exe"),
            str(tmp_path / "local" / "Programs" / "Git" / "cmd" / "git.exe"),
            str(tmp_path / "local" / "Programs" / "Git" / "bin" / "git.exe"),
        ]

    def test_darwin_candidates_cover_homebrew_and_the_apple_shim(self):
        from hermes_cli import update_cmd_git

        assert update_cmd_git._update_git_candidates("darwin") == [
            "/opt/homebrew/bin/git", "/usr/local/bin/git", "/usr/local/opt/git/bin/git", "/usr/bin/git",
        ]

    def test_posix_candidates_match_plugins_cmd(self):
        from hermes_cli import update_cmd_git

        # plugins_cmd._resolve_git_executable's POSIX list, kept identical so both
        # resolvers agree on where a PATH-less git lives.
        assert update_cmd_git._update_git_candidates("linux") == [
            "/usr/bin/git", "/usr/local/bin/git", "/bin/git",
        ]

    def test_no_git_anywhere_returns_none(self, monkeypatch):
        from hermes_cli import update_cmd_git

        monkeypatch.setattr("shutil.which", lambda name: None)
        monkeypatch.setattr(update_cmd_git, "_update_git_candidates", lambda platform=None: [])
        assert update_cmd_git._resolve_update_git(platform="linux") is None


class TestBaseGitCmd:
    @pytest.mark.platforms("windows")
    def test_windows_appends_appendatomically_exactly_once(self, monkeypatch):
        from hermes_cli import update_cmd

        fake = r"C:\Program Files\Git\cmd\git.exe"
        monkeypatch.setattr(update_cmd, "_resolve_update_git", lambda platform=None: fake)
        cmd = update_cmd._base_git_cmd()
        assert cmd == [fake, "-c", "windows.appendAtomically=false"]
        # PR #66427's review: its resolver already carried this flag, so the config
        # invocation ended up with it twice. Pin that it appears exactly once.
        assert cmd.count("windows.appendAtomically=false") == 1

    @pytest.mark.platforms("not windows")
    def test_posix_is_the_resolved_path_alone(self, monkeypatch):
        from hermes_cli import update_cmd

        monkeypatch.setattr(update_cmd, "_resolve_update_git", lambda platform=None: "/usr/bin/git")
        assert update_cmd._base_git_cmd() == ["/usr/bin/git"]

    def test_unresolvable_git_refuses_with_install_instructions(self, monkeypatch, capsys):
        from hermes_cli import update_cmd

        monkeypatch.setattr(update_cmd, "_resolve_update_git", lambda platform=None: None)
        with pytest.raises(SystemExit) as error:
            update_cmd._base_git_cmd()
        assert error.value.code == 1
        out = capsys.readouterr().out
        assert "no usable git executable" in out
        assert "git-scm.com" in out
