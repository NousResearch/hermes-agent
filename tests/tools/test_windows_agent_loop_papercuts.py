"""Windows agent-loop correctness regressions.

Covers the papercut class swept in #84364/#84378's follow-up: silent path
mangling, crashes, and divergent hashing that made day-to-day agent use on
Windows unpleasant. Each test names the issue it pins.
"""

import shlex
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli._subprocess_compat import split_command_line, split_typed_args


class TestTypedCommandArgs:
    """A Windows path typed into ``/cron`` or ``/blueprint`` is saved as typed."""

    @pytest.mark.parametrize("typed", [
        'add "every 1h" Check this --name="my job"',
        "--name='my job' a\"b c\"d",
        r'"say \"hi\"" \"bare\" it\'s',
        r'"ends with a backslash\\" next',
        r"""'single \" kept' "don't" '' "" """,
        "a # b\nc",
        "",
        "don't",
        "l'état",
        'run "unterminated',
        r'"C:\dir\"',
        "a\0b",
        "a\0",
        'say \\"a\0b\\" \0',
    ])
    def test_reads_like_shlex_when_no_other_backslash_is_typed(self, typed):
        def read(split):
            try:
                return split(typed)
            except ValueError as exc:
                return str(exc)

        assert read(split_typed_args) == read(shlex.split)

    @pytest.mark.platforms("windows")
    @pytest.mark.parametrize("typed, expected", [
        (r"C:\Users\me\app.log C:\tmp" "\\", [r"C:\Users\me\app.log", "C:\\tmp\\"]),
        (r'--name="C:\My Files\a.txt"', [r"--name=C:\My Files\a.txt"]),
        (r'"\\server\share\a.txt"', [r"\\server\share\a.txt"]),
        (r"my\ file", ["my\\", "file"]),
    ])
    def test_windows_keeps_backslashes(self, typed, expected):
        assert split_typed_args(typed) == expected

    def test_long_backslash_run_is_not_quadratic(self):
        start = time.perf_counter()
        split_typed_args("\\" * 100_000 + " x")
        assert time.perf_counter() - start < 5

    @pytest.mark.platforms("windows")
    def test_gates_before_the_cron_handler_split_the_same_way(self):
        from gateway.session_commands import command_verdict
        from hermes_cli.gateway_setting_commands import _unbounded

        typed = "add 1h C:\\dir\\"
        assert command_verdict("cron", typed) == "control"
        assert _unbounded("cron", typed)

    @pytest.mark.platforms("linux", "macos")
    def test_posix_escapes_are_unchanged(self):
        assert split_typed_args(r"my\ file a\\b") == ["my file", "a\\b"]

    @pytest.mark.platforms("windows")
    def test_cron_saves_typed_path(self):
        from cron.jobs import load_jobs
        from hermes_cli.cli_cron_lines import cron_command_lines

        cron_command_lines(r'add "every 1h" Summarise C:\Users\me\app.log')
        job = load_jobs()[-1]
        assert job["prompt"] == r"Summarise C:\Users\me\app.log"
        cron_command_lines(rf"edit {job['id']} --prompt C:\Users\me\new.log")
        assert load_jobs()[-1]["prompt"] == r"C:\Users\me\new.log"

    @pytest.mark.platforms("windows")
    def test_blueprint_saves_typed_path(self):
        from cron.jobs import load_jobs
        from hermes_cli.cli_commands_mixin import CLICommandsMixin

        cli = SimpleNamespace(_console_print=lambda *args, **kwargs: None)
        CLICommandsMixin._handle_blueprint_command(cli, "/blueprint\u00a0custom-reminder what=C:\\Users\\me\\todo.txt")
        assert r"C:\Users\me\todo.txt" in load_jobs()[-1]["prompt"]

    def test_unclosed_quote_is_reported_by_cron_and_split_on_spaces_by_blueprint(self):
        from cron.jobs import load_jobs
        from hermes_cli.blueprint_cmd import handle_blueprint_command
        from hermes_cli.cli_cron_lines import cron_command_lines

        with pytest.raises(ValueError):
            cron_command_lines('add "every 1h" say "hi')
        handle_blueprint_command('custom-reminder what="open')
        assert '"open' in load_jobs()[-1]["prompt"]


class TestSplitCommandLine:
    """#83934 / #78293 — backslashes in Windows paths must survive splitting."""

    @pytest.mark.platforms("windows")
    def test_windows_path_backslashes_preserved(self):
        argv = split_command_line(r"sessions export C:\Users\me\Desktop\out.jsonl")
        assert argv == ["sessions", "export", r"C:\Users\me\Desktop\out.jsonl"]

    @pytest.mark.platforms("windows")
    def test_quoted_path_with_spaces(self):
        argv = split_command_line(r'run "C:\Program Files\App\tool.exe" --flag')
        assert argv == ["run", r"C:\Program Files\App\tool.exe", "--flag"]

    @pytest.mark.platforms("windows")
    def test_bare_hook_command_path(self):
        argv = split_command_line(r"C:\Users\u\.local\bin\dcg.exe --hook pre")
        assert argv[0] == r"C:\Users\u\.local\bin\dcg.exe"

    @pytest.mark.platforms("linux")
    def test_posix_behavior_unchanged(self):
        assert split_command_line("echo 'a b' c") == ["echo", "a b", "c"]

    def test_unbalanced_quote_raises(self):
        with pytest.raises(ValueError):
            split_command_line('run "unterminated')


class TestShellHooksWindowsPaths:
    """#78293 — hook script paths with backslashes resolve correctly."""

    @pytest.mark.platforms("windows")
    def test_command_script_path_keeps_backslashes(self):
        from agent.shell_hooks.consent import _command_script_path

        path = _command_script_path(r"C:\hooks\guard.py --strict")
        assert path == r"C:\hooks\guard.py"

    @pytest.mark.platforms("windows")
    def test_script_is_executable_finds_real_file(self, tmp_path):
        from agent.shell_hooks import script_is_executable

        script = tmp_path / "hook.py"
        script.write_text("print('ok')\n", encoding="utf-8")

        assert script_is_executable(f'python "{script}"') or script_is_executable(
            f"python {script}"
        )


class TestWindowsMarketingVersion:
    """#51755 — Windows 11 must not be reported as Windows 10."""

    @pytest.mark.platforms("windows")
    def test_matches_build_number(self):
        from agent.prompt_builder import _windows_marketing_version

        build = sys.getwindowsversion().build
        expected = "11" if build >= 22000 else "10"
        assert _windows_marketing_version() == expected


class TestAutocompleteDevicePaths:
    """#42016 — a relpath ValueError on a device path must not escape the completer."""

    def test_relpath_valueerror_is_skipped_not_raised(self, tmp_path, monkeypatch):
        import os
        import subprocess

        from hermes_cli import commands_completion as cc

        monkeypatch.chdir(tmp_path)
        cwd = os.getcwd()
        # An absolute path relpath cannot express relative to cwd (Windows: a
        # device path such as \\.\nul, or another drive letter).
        device = os.path.abspath(os.path.join(os.sep, "nul-device"))
        real = os.path.join(cwd, "real.txt")

        monkeypatch.setattr(cc.shutil, "which", lambda name: "/fake/rg" if name == "rg" else None)
        monkeypatch.setattr(
            cc.subprocess, "run",
            lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, f"{device}\n{real}\n", ""),
        )
        real_relpath = os.path.relpath

        def _relpath(path, start=None):
            # Windows raises ValueError for device paths / paths on another drive.
            if path == device:
                raise ValueError("path is on a different mount than start")
            return real_relpath(path, start)

        monkeypatch.setattr(cc.os.path, "relpath", _relpath)

        files = cc.SlashCommandCompleter()._get_project_files()

        assert files == ["real.txt"]


class TestBrowserScreenshotPathRegex:
    """#83884 — Windows drive-letter screenshot paths must be detected."""

    def _re(self):
        from tools.browser_use_cli import _IMAGE_PATH_RE

        return _IMAGE_PATH_RE

    def test_windows_backslash_path(self):
        m = self._re().findall(r"Saved screenshot to C:\Users\u\shots\page.png done")
        assert m == [r"C:\Users\u\shots\page.png"]

    def test_windows_forward_slash_path(self):
        m = self._re().findall("shot: C:/Users/u/shots/page.jpeg")
        assert m == ["C:/Users/u/shots/page.jpeg"]

    def test_posix_path_still_matches(self):
        m = self._re().findall("wrote /tmp/bu-task/shot.webp")
        assert m == ["/tmp/bu-task/shot.webp"]

    def test_plain_words_do_not_match(self):
        assert self._re().findall("no images here, just prose.png-like text /x") == []


class TestSkillHashSymmetry:
    """#62310 — disk hash and bundle hash must agree on every OS."""

    def _make_skill(self, root: Path) -> Path:
        skill = root / "demo-skill"
        (skill / "references" / "methods").mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: demo\n---\nbody\n", encoding="utf-8")
        (skill / "references" / "methods" / "x.md").write_text("x\n", encoding="utf-8")
        # Mixed-case name exercises the case-sensitive sort divergence.
        (skill / "Zeta.md").write_text("z\n", encoding="utf-8")
        return skill

    def test_disk_and_bundle_hashes_match(self, tmp_path):
        from tools.skills_guard import content_hash
        from tools.skills_hub_install import bundle_content_hash
        from tools.skills_hub_models import SkillBundle

        skill = self._make_skill(tmp_path)
        disk = content_hash(skill)

        files = {}
        for f in skill.rglob("*"):
            if f.is_file():
                # Native separators — what Windows bundle construction produces.
                files[str(f.relative_to(skill))] = f.read_bytes()
        bundle = SkillBundle(
            name="demo-skill", files=files, source="test",
            identifier="test/demo-skill", trust_level="community",
        )
        assert bundle_content_hash(bundle) == disk

    def test_backslash_and_posix_keys_hash_identically(self):
        from tools.skills_hub_install import bundle_content_hash
        from tools.skills_hub_models import SkillBundle

        posix = SkillBundle(
            name="s",
            files={"references/a.md": b"a", "SKILL.md": b"s"},
            source="test",
            identifier="t/s",
            trust_level="community",
        )
        windows = SkillBundle(
            name="s",
            files={"references\\a.md": b"a", "SKILL.md": b"s"},
            source="test",
            identifier="t/s",
            trust_level="community",
        )
        assert bundle_content_hash(posix) == bundle_content_hash(windows)


class TestLineEndingPreservation:
    """Pin LF preservation on Windows write/patch paths.

    A live Windows session saw a repo-LF file (agent/prompt_builder.py)
    come back full-CRLF after an edit, exploding the git diff to every
    line (4699-line churn). The flip is not reproducible through the
    current tool APIs — these tests pin the correct behavior so any
    regression on the Windows write path (bash stdin streaming, temp-file
    rename) is caught immediately rather than corrupting user repos.
    """

    def test_write_file_preserves_lf_on_overwrite(self, tmp_path):
        from tools.builtin.files.tool import write_file_tool
        import json

        p = tmp_path / "mod.py"
        p.write_bytes(b"a = 1\nb = 2\n")
        res = json.loads(write_file_tool(path=str(p), content="a = 1\nb = 22\n"))
        assert res.get("success", True)
        assert b"\r\n" not in p.read_bytes()

    def test_patch_preserves_lf_multiline(self, tmp_path):
        from tools.builtin.files.tool import patch_tool
        import json

        p = tmp_path / "mod.py"
        p.write_bytes(b"def f():\n    return 1\n\ndef g():\n    return 2\n")
        res = json.loads(patch_tool(
            mode="replace", path=str(p),
            old_string="    return 1", new_string="    return 100",
        ))
        assert res.get("success")
        data = p.read_bytes()
        assert b"\r\n" not in data
        assert b"return 100" in data

    def test_patch_preserves_crlf_file(self, tmp_path):
        from tools.builtin.files.tool import patch_tool
        import json

        p = tmp_path / "mod.py"
        p.write_bytes(b"def f():\r\n    return 1\r\n")
        res = json.loads(patch_tool(
            mode="replace", path=str(p),
            old_string="    return 1", new_string="    return 100",
        ))
        assert res.get("success")
        data = p.read_bytes()
        # CRLF file stays CRLF — no mixed endings after an LF-args patch.
        assert b"\r\n" in data
        assert b"return 100\r\n" in data
        assert b"\n\n" not in data.replace(b"\r\n", b"")
