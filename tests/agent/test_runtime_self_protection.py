"""The runtime's own interpreter/venv is not agent-deletable (#58748).

A Hermes session asked to clean up "older Pythons" removed the base
interpreter its own venv pointed at; the next boot died with ``uv trampoline
failed to spawn Python child process``. These tests pin both defense layers:

* the approval floor (``_floor_block``) must hard-block shell commands that
  delete the running interpreter/venv/base — even under yolo;
* the file-safety write classifier must deny writes/deletes to them.

The ``_protected_snapshot`` cache is keyed on (executable, prefix), so tests
swap ``sys`` attributes and let the cache key change with them.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

from agent import runtime_self_protection as rsp


@pytest.fixture
def fake_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A venv whose pyvenv.cfg points at a uv-managed base interpreter."""
    venv = tmp_path / "hermes-agent" / "venv"
    venv.mkdir(parents=True)
    exe_dir = venv / ("Scripts" if sys.platform == "win32" else "bin")
    exe_dir.mkdir()
    exe = exe_dir / ("python.exe" if sys.platform == "win32" else "python")
    exe.write_text("", encoding="utf-8")

    uv_base = tmp_path / "uv" / "python" / "cpython-3.11.9-windows-x86_64-none"
    uv_base.mkdir(parents=True)
    base_exe_dir = uv_base / ("Scripts" if sys.platform == "win32" else "bin")
    base_exe_dir.mkdir()
    (base_exe_dir / ("python.exe" if sys.platform == "win32" else "python")).write_text("", encoding="utf-8")

    home_dir = str(base_exe_dir)
    (venv / "pyvenv.cfg").write_text(
        f"home = {home_dir}\nversion = 3.11.9\ninclude-system-site-packages = false\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.setattr(sys, "prefix", str(venv))
    rsp._protected_snapshot.cache_clear()
    yield {"exe": str(exe), "venv": str(venv), "uv_base": str(uv_base), "base_dir": home_dir}
    rsp._protected_snapshot.cache_clear()


def test_rm_of_running_interpreter_is_detected(fake_runtime):
    assert rsp.command_deletes_runtime(f'rm "{fake_runtime["exe"]}"') is not None


def test_rm_rf_of_own_venv_is_detected(fake_runtime):
    assert rsp.command_deletes_runtime(f"rm -rf {fake_runtime['venv']}") is not None


def test_rm_of_base_interpreter_is_detected(fake_runtime):
    base_exe = os.path.join(fake_runtime["base_dir"], os.listdir(fake_runtime["base_dir"])[0])
    assert rsp.command_deletes_runtime(f"sudo rm -f '{base_exe}'") is not None


def test_rm_of_whole_uv_install_dir_is_detected(fake_runtime):
    assert rsp.command_deletes_runtime(f"rm -rf {fake_runtime['uv_base']}") is not None


def test_uv_python_uninstall_of_running_version_is_detected(fake_runtime):
    assert rsp.command_deletes_runtime("uv python uninstall 3.11") is not None


def test_uv_python_uninstall_all_is_detected(fake_runtime):
    assert rsp.command_deletes_runtime("uv python uninstall --all") is not None


def test_uv_python_uninstall_of_other_version_is_allowed(fake_runtime):
    assert rsp.command_deletes_runtime("uv python uninstall 3.9") is None


def test_find_delete_over_own_venv_is_detected(fake_runtime):
    # Both are deletes under the protected root: an unfiltered -delete removes
    # the interpreter itself, and a filtered one still deletes protected files.
    assert rsp.command_deletes_runtime(f"find '{fake_runtime['venv']}' -delete") is not None
    assert rsp.command_deletes_runtime(f"find '{fake_runtime['venv']}' -name __pycache__ -delete") is not None
    assert rsp.command_deletes_runtime("find /tmp -name __pycache__ -delete") is None


def test_rm_of_unrelated_venv_is_allowed(fake_runtime, tmp_path):
    other = tmp_path / "project" / ".venv"
    other.mkdir(parents=True)
    assert rsp.command_deletes_runtime(f"rm -rf {other}") is None


def test_windows_del_and_powershell_spellings(fake_runtime, monkeypatch):
    with mock.patch.object(os, "name", "nt"):
        exe = fake_runtime["exe"]
        assert rsp.command_deletes_runtime(f'del "{exe}"') is not None
        assert rsp.command_deletes_runtime(f'Remove-Item -Recurse -Force "{exe}"') is not None
        assert rsp.command_deletes_runtime(f"rd /s /q {fake_runtime['venv']}") is not None


def test_mkdir_over_protected_path_not_flagged_as_delete(fake_runtime):
    # mkdir touches the venv dir but deletes nothing — command layer says fine
    # (the file-safety layer still denies the write).
    assert rsp.command_deletes_runtime(f"mkdir -p {fake_runtime['venv']}") is None


def test_is_protected_path_covers_venv_children_and_base(fake_runtime):
    site = os.path.join(fake_runtime["venv"], "lib", "site-packages", "x.py")
    assert rsp.is_protected_path(site) is not None
    assert rsp.is_protected_path(fake_runtime["base_dir"]) is not None
    assert rsp.is_protected_path("/tmp/scratch.txt") is None


@pytest.mark.platforms("macos")
def test_another_letter_case_of_the_venv_is_protected(fake_runtime):
    """macOS opens ``VENV`` as ``venv``, while ``realpath`` keeps the typed case."""
    from agent.file_safety import _classify_write_denial

    recased = os.path.join(os.path.dirname(fake_runtime["venv"]), "VENV")
    assert rsp.command_deletes_runtime(f'rm -rf "{recased}"') is not None
    assert _classify_write_denial(os.path.join(recased, "pyvenv.cfg")) == "credential"
    assert rsp.command_deletes_runtime(f'rm -rf "{recased}-old"') is None


def test_file_safety_denies_write_to_running_interpreter(fake_runtime):
    from agent.file_safety import _classify_write_denial

    assert _classify_write_denial(fake_runtime["exe"]) == "credential"
    assert _classify_write_denial(os.path.join(fake_runtime["venv"], "pyvenv.cfg")) == "credential"


def test_file_safety_allows_unrelated_paths(fake_runtime, tmp_path):
    from agent.file_safety import _classify_write_denial

    scratch = tmp_path / "scratch.txt"
    assert _classify_write_denial(str(scratch)) is None


def test_approval_floor_blocks_runtime_delete_even_under_yolo(fake_runtime, monkeypatch):
    from approval import gate as approval

    monkeypatch.setattr(approval, "_yolo_active", lambda: True)
    result = approval._floor_block(f'rm -rf "{fake_runtime["venv"]}"')
    assert result is not None
    assert result.get("approved") is False


def test_check_all_guards_blocks_runtime_delete(fake_runtime, monkeypatch):
    from approval import gate as approval

    # Outside CLI/gateway/ask contexts with yolo on, the floor is the only
    # thing standing; it must still block.
    monkeypatch.setattr(approval, "_yolo_active", lambda: True)
    result = approval.check_all_command_guards(f'rm "{fake_runtime["exe"]}"', "local")
    assert result.get("approved") is False


def test_normal_command_unaffected(fake_runtime, monkeypatch):
    from approval import gate as approval

    monkeypatch.setattr(approval, "_yolo_active", lambda: True)
    assert approval.check_all_command_guards("ls /tmp", "local").get("approved") is True


# --- a relative delete target follows a preceding `cd` (#143691) -------------
#
# A relative target used to be resolved against the process cwd only, so the
# shell's own `cd` was ignored: `cd <project>; rm -rf .` was blocked whenever the
# process cwd happened to be an ancestor of the install (the gateway's cwd is
# usually the user's home), while `cd ~/.hermes/hermes-agent && rm -rf venv` —
# the delete this floor exists for — passed.


def test_relative_delete_after_cd_resolves_against_that_directory(fake_runtime, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the process cwd is an ancestor of the install
    project = tmp_path / "projects" / "x"
    project.mkdir(parents=True)
    assert rsp.command_deletes_runtime(f"cd {project}; find . -name __pycache__ -prune -exec rm -r {{}} +") is None
    assert rsp.command_deletes_runtime(f"cd {project} && rm -rf .") is None
    # Control: the same delete spelled absolutely was never a hit.
    assert rsp.command_deletes_runtime(f"find {project} -name __pycache__ -prune -exec rm -r {{}} +") is None


def test_cd_into_the_install_blocks_a_relative_venv_delete(fake_runtime, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    install = tmp_path / "hermes-agent"
    assert rsp.command_deletes_runtime(f"cd {install} && rm -rf venv") is not None
    assert rsp.command_deletes_runtime(f"cd {install}; rm -rf ./venv/bin") is not None
    assert rsp.command_deletes_runtime(f"cd {install} && find . -name '*.pyc' -delete") is not None
    # No `cd` at all: a relative target keeps its process-cwd reading.
    assert rsp.command_deletes_runtime("rm -rf hermes-agent") is not None


def test_cd_tracks_tilde_and_chained_segments(fake_runtime, tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "projects" / "x").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(tmp_path)
    assert rsp.command_deletes_runtime("cd ~/projects/x && rm -rf .") is None
    assert rsp.command_deletes_runtime(f"cd {tmp_path}; cd hermes-agent && rm -rf venv") is not None


def test_unresolvable_cd_falls_back_to_the_process_cwd(fake_runtime, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # `cd "$TARGET"` and `cd -` are not statically knowable: keep the process-cwd
    # reading rather than guessing a directory the shell may not enter.
    assert rsp.command_deletes_runtime('cd "$TARGET" && rm -rf .') is not None
    assert rsp.command_deletes_runtime("cd - && rm -rf .") is not None


def test_a_cd_or_pushd_that_does_not_go_home_keeps_the_old_directory(fake_runtime, tmp_path, monkeypatch):
    # A quoted or escaped `~` is a literal name, `~+` is $PWD, `cd ""` stays put, a bare `pushd`
    # or `pushd +N` / `-N` rotates the directory stack, `pushd -n` never moves, a glob is the
    # shell's to expand, a `;` inside quotes is no separator, and `cd -- -L` names a directory.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path / "hermes-agent")
    (tmp_path / "hermes-agent" / "child'").mkdir()
    for cd in ("cd '~'", 'cd "~"', "cd \\~", "pushd", f"cd '{tmp_path};missing'", "cd child';missing'", "cd -- -L"):
        assert rsp.command_deletes_runtime(f"{cd}; rm -rf venv") is not None, cd
    for cd in ("cd ~+", 'cd ""', "pushd +0", "pushd -0", "cd ../hermes-*", f"pushd -n {tmp_path}"):
        for joiner in (";", "&&"):
            assert rsp.command_deletes_runtime(f"{cd} {joiner} rm -rf venv") is not None, f"{cd} {joiner}"


def test_cd_dash_p_keeps_the_old_directory(fake_runtime, tmp_path, monkeypatch):
    # `cd -P` enters the symlink's target, so a later `cd ..` returns to the install.
    install = tmp_path / "hermes-agent"
    (install / "child").mkdir()
    (tmp_path / "link").symlink_to(install / "child")
    monkeypatch.chdir(install)
    for cd in ("cd -P", "cd -LP"):
        assert rsp.command_deletes_runtime(f"{cd} {tmp_path / 'link'}; cd ..; rm -rf ../hermes-agent/venv") is not None, cd


def test_a_cd_into_a_missing_dir_keeps_the_directory_the_shell_reached(fake_runtime, tmp_path, monkeypatch):
    # Each missing `cd` fails and leaves the shell in the install; enough of them used to
    # push the install out of the capped candidate set, leaving only the process cwd.
    install = tmp_path / "hermes-agent"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    for count in (3, 9, 40):
        misses = "; ".join(f"cd missing{i}" for i in range(count))
        assert rsp.command_deletes_runtime(f"cd {install} && {misses}; rm -rf venv") is not None, count


def test_a_reassigned_home_makes_a_bare_cd_unknowable(fake_runtime, tmp_path, monkeypatch):
    install = tmp_path / "hermes-agent"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv("HOME", str(elsewhere))
    monkeypatch.chdir(install)
    for cd in ("cd", "cd ~"):
        assert rsp.command_deletes_runtime(f"cd {elsewhere}; HOME={install}; {cd}; rm -rf venv") is not None, cd
    assert rsp.command_deletes_runtime(f"cd {install}; cd; rm -rf venv") is None


def test_cd_does_not_hide_an_absolute_or_dollar_home_target(fake_runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    assert rsp.command_deletes_runtime(f"cd {elsewhere} && rm -rf $HOME/hermes-agent/venv") is not None
    assert rsp.command_deletes_runtime(f"cd {elsewhere} && rm -rf ${{HOME}}/hermes-agent/venv") is not None


def test_a_cd_that_may_not_move_the_shell_keeps_the_old_directory(fake_runtime, tmp_path, monkeypatch):
    # `||` runs the delete only when the cd FAILED, a piped cd runs in a subshell,
    # and after `;` a cd into a missing directory leaves the shell where it was.
    install = tmp_path / "hermes-agent"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(install)
    assert rsp.command_deletes_runtime(f"cd {elsewhere} || rm -rf venv") is not None
    assert rsp.command_deletes_runtime(f"cd {elsewhere} | rm -rf venv") is not None
    assert rsp.command_deletes_runtime(f"cd {tmp_path / 'missing'}; rm -rf venv") is not None
    # A cd that certainly moved the shell elsewhere does clear the relative target.
    assert rsp.command_deletes_runtime(f"cd {elsewhere}; rm -rf venv") is None
    # A cd that fails here may succeed in the shell's own cwd, so this keeps main's reading.
    assert rsp.command_deletes_runtime(f"cd {tmp_path / 'missing'} && rm -rf venv") is not None


def test_a_failed_and_chain_does_not_carry_its_cd_past_the_list(fake_runtime, tmp_path, monkeypatch):
    # A failing `cd` skips the rest of its `&&` chain; a later `;`/`||` segment
    # then runs in the directory the shell was in before the chain.
    install = tmp_path / "hermes-agent"
    monkeypatch.chdir(install)
    missing = tmp_path / "missing"
    assert rsp.command_deletes_runtime(f"cd {missing} && echo ok; rm -rf venv") is not None
    assert rsp.command_deletes_runtime(f"cd {missing} && true || rm -rf venv") is not None
    assert rsp.command_deletes_runtime(f"cd {missing} && true\nrm -rf venv") is not None
    # After a `||` the cd itself may be skipped while the delete still runs.
    (tmp_path / "elsewhere").mkdir()
    assert rsp.command_deletes_runtime(f"true || cd {tmp_path / 'elsewhere'} && rm -rf venv") is not None


def test_only_a_bare_cd_builtin_moves_the_shell(fake_runtime, tmp_path, monkeypatch):
    install = tmp_path / "hermes-agent"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(install)
    assert rsp.command_deletes_runtime(f"true | cd {elsewhere} && rm -rf venv") is not None
    for prefix in ("sudo cd", "env cd", "/usr/bin/cd"):
        assert rsp.command_deletes_runtime(f"{prefix} {elsewhere}; rm -rf venv") is not None, prefix
    if os.name != "nt":
        assert rsp.command_deletes_runtime(f"CD {elsewhere}; rm -rf venv") is not None
    assert rsp.command_deletes_runtime(f"cd {elsewhere} {tmp_path}; rm -rf venv") is not None


def test_a_pipeline_continued_on_the_next_line_keeps_its_cd_in_a_subshell(fake_runtime, tmp_path, monkeypatch):
    install = tmp_path / "hermes-agent"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(install)
    for gap in ("\n", "\n\n", " # note\n", " \\\n"):
        assert rsp.command_deletes_runtime(f"true |{gap}cd {elsewhere} && rm -rf venv") is not None, repr(gap)
    # A comment hides its own separators: the cd below never runs.
    assert rsp.command_deletes_runtime(f"# note; cd {elsewhere}\nrm -rf venv") is not None


def test_a_cd_the_walk_does_not_model_brings_back_the_process_cwd(fake_runtime, tmp_path, monkeypatch):
    # After a certain `cd`, a later directory change the walk cannot follow still moves the shell.
    install = tmp_path / "hermes-agent"
    (install / "child").mkdir()
    monkeypatch.chdir(install)
    for move in ("if true; then cd ..; fi", "builtin cd ..", "command cd ..", "{ cd ..; }", "eval 'cd ..'", "up() { cd ..; }; up",
                 "if true; then pushd ..; fi"):
        assert rsp.command_deletes_runtime(f"cd child; {move}; rm -rf venv") is not None, move


def test_a_cd_target_removed_earlier_in_the_command_does_not_count(fake_runtime, tmp_path, monkeypatch):
    install = tmp_path / "hermes-agent"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(install)
    assert rsp.command_deletes_runtime(f"rm -rf {elsewhere}; cd {elsewhere}; rm -rf venv") is not None


def test_cdpath_makes_a_relative_cd_unknowable(fake_runtime, tmp_path, monkeypatch):
    # With CDPATH set, `cd hermes-agent` from inside the install re-enters it
    # instead of failing on the missing `./hermes-agent`.
    monkeypatch.chdir(tmp_path / "hermes-agent")
    assert rsp.command_deletes_runtime(f"export CDPATH={tmp_path}; cd hermes-agent && rm -rf venv") is not None
    monkeypatch.setenv("CDPATH", str(tmp_path))
    assert rsp.command_deletes_runtime("cd hermes-agent && rm -rf venv") is not None


def test_many_cds_into_missing_dirs_stay_linear(fake_runtime, tmp_path, monkeypatch):
    import time

    monkeypatch.chdir(tmp_path / "hermes-agent")
    cds = "; ".join(f"cd d{i}" for i in range(40))
    began = time.monotonic()
    assert rsp.command_deletes_runtime(f"{cds}; rm -rf venv") is not None
    assert rsp.command_deletes_runtime(cds.replace("; ", "\n") + "\nrm -rf zz") is None
    assert time.monotonic() - began < 2


def test_a_cd_the_walk_thinks_fails_still_checks_an_absolute_target(fake_runtime, tmp_path, monkeypatch):
    # The terminal session's cwd is not the process cwd, so `frontend` can exist where the
    # shell runs even though it is missing here: the delete after `&&` still runs.
    monkeypatch.chdir(tmp_path)
    venv = fake_runtime["venv"]
    for move in ("cd frontend", "pushd frontend"):
        assert rsp.command_deletes_runtime(f"{move} && rm -rf {venv}") is not None, move
        assert rsp.command_deletes_runtime(f"{move} && find {venv} -delete") is not None, move
    # `cd -L` resolves `..` before the lookup: link/../safe is tmp_path/safe for bash.
    (tmp_path / "safe").mkdir()
    (tmp_path / "elsewhere" / "child").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "elsewhere" / "child")
    assert rsp.command_deletes_runtime(f"cd -L {tmp_path / 'link' / '..' / 'safe'} && rm -rf {venv}") is not None


def test_a_bare_assignment_keeps_the_or_that_follows_it(fake_runtime, tmp_path, monkeypatch):
    # `FOO=x` succeeds, so `|| cd ..` never runs and the delete reads from the install's parent.
    install = Path(fake_runtime["venv"]).parent
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    for assign in ("FOO=x", f"HOME={install}"):
        for tail in (" ; rm -rf ../hermes-agent/venv", " && rm -rf ../hermes-agent/venv", "\nrm -rf ../hermes-agent/venv"):
            command = f"{assign} || cd ..{tail}"
            assert rsp.command_deletes_runtime(command) is not None, command


# --- a command behind `&`, a group or a shell keyword is read too -------------
#
# The delete was only recognised as the first word after a newline, `;`, `&&`,
# `||` or `|`. Behind a lone `&`, inside `( ... )` / `{ ...; }` or after a shell
# keyword (`then`, `do`, `!`) the same `rm` ran unseen. Such a command is judged
# by the targets that need no directory; the `cd` walk above is left as it was.


def test_a_delete_after_a_background_ampersand_is_detected(fake_runtime, tmp_path):
    exe, venv = fake_runtime["exe"], fake_runtime["venv"]
    for command in (
        f"true & rm -f {exe}",
        f"true |& rm -f {exe}",
        f"sleep 1& rm -f {exe}",
        f"true & sleep 1 & rm -rf {venv}",
        f"true & sudo rm -rf {venv}",
        f"true & FOO=1 rm -rf '{venv}'",
        f"true & find {venv} -name '*.pyc' -delete",
        "true & uv python uninstall 3.11",
        f"cd {tmp_path} & rm -rf {venv}",
        f"python -c 'import time; time.sleep(9)' & rm -rf {venv}",  # the walk splits at the quoted `;`
        f"grep -E 'a|b' log & rm -rf {venv}",
        f"# don't wait\ntrue & rm -rf {venv}",
        f"true & rm -rf &>/dev/null {venv}",
        f"true & rm -rf 2>&1 {venv}",
        f"rm -rf {venv}& echo ok",
        "uv python uninstall 3.11&",
    ):
        assert rsp.command_deletes_runtime(command) is not None, command
    other = tmp_path / "other-venv"
    for command in (f"true & rm -rf {other}", f"true & echo {venv}", f"ls {venv} & rm -rf {other}",
                    "true & uv python uninstall 3.9"):
        assert rsp.command_deletes_runtime(command) is None, command


def test_an_ampersand_that_is_text_or_a_redirection_starts_nothing(fake_runtime):
    venv = fake_runtime["venv"]
    for command in (
        f'echo "a & rm -rf {venv}"',
        f"echo 'a & rm -rf {venv}'",
        f'echo "a \\" & rm -rf {venv}"',
        f"echo a \\& rm -rf {venv}",
        f"echo $'it\\'s & rm -rf {venv}'",
        f"echo hi >& rm {venv}",  # bash: both streams go to a file named `rm`
        f'echo "a; b & rm -rf {venv}"',
        f"make # start & rm -rf {venv}",
    ):
        assert rsp.command_deletes_runtime(command) is None, command


def test_a_grouped_or_keyword_led_delete_is_detected(fake_runtime, tmp_path):
    exe, venv = fake_runtime["exe"], fake_runtime["venv"]
    for command in (
        f"(rm -f {exe})",
        f"( rm -f {exe} )",
        f"( (rm -f {exe}) )",
        f'(rm -rf "{venv}")',
        f"{{ rm -f {exe}; }}",
        f"true && (rm -f {exe})",
        f"(true; rm -rf {venv})",
        f"sleep 1 & {{ rm -rf {venv}; }}",
        f"sleep 1 & (rm -rf {venv})",
        f"! rm -f {exe}",
        f"if true; then rm -f {exe}; fi",
        f"if rm -f {exe}; then true; fi",
        f"if false; then true; elif rm -f {exe}; then true; fi",
        f"if false; then true; else rm -f {exe}; fi",
        f"for i in 1; do rm -f {exe}; done",
        f"while rm -f {exe}; do true; done",
        f"until rm -f {exe}; do true; done",
        f"(sudo rm -f {exe})",
        f"(find {venv} -delete)",
        "(uv python uninstall 3.11)",
        "true && (uv python uninstall cpython-3.11.9)",
        "if true; then uv python uninstall --all; fi",
        f"time (rm -rf {venv})",
        f"(rm -rf {venv}) 2>/dev/null",
        f"time {{ rm -rf {venv}; }}",
        f"true & time ! rm -rf {venv}",
    ):
        assert rsp.command_deletes_runtime(command) is not None, command
    other = tmp_path / "other-venv"
    for command in (f"(rm -rf {other})", f"{{ rm -rf {other}; }}", f"if true; then rm -rf {other}; fi",
                    f"(echo {venv})", f"if true; then ls {venv}; fi", "(uv python uninstall 3.9)"):
        assert rsp.command_deletes_runtime(command) is None, command


def test_a_relative_delete_in_a_group_is_not_read_from_a_directory_it_may_have_left(fake_runtime, tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(Path(fake_runtime["venv"]).parent)  # a relative `venv` here is the runtime's
    for command in (
        f"(cd {project} && rm -rf venv)",
        f"cd {project} && if [ -d venv ]; then rm -rf venv; fi",
        f"cd {project} && for v in a b; do rm -rf venv; done",
        f"if cd {project}; then rm -rf venv; fi",
        f"cd {project} && (./server &) && rm -rf venv",
        f"cd {project} && ./server & rm -rf venv",
    ):
        assert rsp.command_deletes_runtime(command) is None, command
    monkeypatch.chdir(tmp_path)  # an ancestor of the install, like a gateway started from home
    for command in (
        f"(cd {project} && rm -rf ./)",
        f"cd {project} && if true; then find . -name '*.pyc' -delete; fi",
        f'cd {project} && wget -q "https://example.invalid/d?id=1&export=download" && find . -name "*.map" -delete',
        f"cd {project} && sed -i 's/x/[&]/' f.txt && find . -name '*.bak' -delete",
    ):
        assert rsp.command_deletes_runtime(command) is None, command


def test_a_target_the_shell_moves_or_builds_is_not_judged_behind_a_group(fake_runtime, tmp_path, monkeypatch):
    install = Path(fake_runtime["venv"]).parent
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))  # an ancestor of the install
    monkeypatch.setenv("PWD", str(install))
    for name in ("VIRTUAL_ENV", "CONDA_PREFIX", "APP_DIR"):
        monkeypatch.setenv(name, fake_runtime["venv"])
    monkeypatch.chdir(install)
    for command in (
        "rm -rf /tmp/build-$(basename $HOME)",  # the `)` closes the substitution, not a group
        "rm -f /tmp/lock.$(stat -c %u ~)",
        "(rm -rf /tmp/build-$(basename $HOME))",
        "(rm -rf /tmp/b-$(basename ~) /tmp/c)",
        "rm -rf ./build # (not ~)",
        f'(cd {project} && rm -rf "$PWD/venv")',
        f'cd {project} && if [ -d venv ]; then rm -rf "$PWD/venv"; fi',
        f"cd {project} && for v in a b; do rm -rf ${{PWD}}/venv; done",
        f"export HOME={project}; make; if true; then find $HOME -type f -delete; fi",
        f"HOME={project}; (rm -rf ~/hermes-agent/venv)",
        # activation or the line itself sets these; this process's value names the runtime
        f'cd {project} && . .venv/bin/activate && if true; then rm -rf "$VIRTUAL_ENV"; fi',
        '(rm -rf "${CONDA_PREFIX}")',
        f"APP_DIR={project}; make; (rm -rf $APP_DIR)",
        "export JAVA_HOME=/opt/jdk; if true; then rm -f /tmp/build.log # keep $HOME\nfi",
        "true & rm ~\x00",  # no account lookup can be made for it: not a path, not an error
    ):
        assert rsp.command_deletes_runtime(command) is None, command
    assert rsp.command_deletes_runtime("(rm -rf ~/hermes-agent/venv)") is not None
    assert rsp.command_deletes_runtime("if true; then rm -rf $HOME/hermes-agent/venv; fi") is not None
    for command in (  # another variable's name may end in HOME; an unassigned one keeps its value
        "export HERMES_HOME=/tmp/h; if true; then rm -rf ~/hermes-agent/venv; fi",
        "export JAVA_HOME=/opt/jdk && (rm -rf $HOME/hermes-agent/venv)",
        "true & rm -rf $APP_DIR",
        "(rm -rf ~/hermes-agent/venv) # a note :(",
    ):
        assert rsp.command_deletes_runtime(command) is not None, command


def test_only_a_real_comment_ends_a_command_behind_a_group(fake_runtime):
    venv = fake_runtime["venv"]
    wrappers = ("({}\n)", "true & {}", "if true; then {}\nfi", "{{ {}\n}}")
    for wrapper in wrappers:
        for name in ("'#old#'", '"#lock"', "\\#tmp", "a\\ #b", "x#y"):  # a file name, quoted or escaped
            command = wrapper.format(f"rm -rf {name} {venv}")
            assert rsp.command_deletes_runtime(command) is not None, command
        for note in ("# don't touch", "# a note :("):
            command = wrapper.format(f"rm -rf {venv} {note}")
            assert rsp.command_deletes_runtime(command) is not None, command
        for harmless in (f"rm -f /tmp/build.log # keep {venv}", f"find {venv} -name '*.log' # -delete",
                         f"find {venv} -name '*.log' # not -exec rm"):
            command = wrapper.format(harmless)
            assert rsp.command_deletes_runtime(command) is None, command
        command = wrapper.format(f"find {venv} -name '#*#' -delete # old")
        assert rsp.command_deletes_runtime(command) is not None, command
    assert rsp.command_deletes_runtime(f"make # then (see below); (rm -rf {venv})") is None
    assert rsp.command_deletes_runtime(f"make \\\n# then (see below); (rm -rf {venv})") is None
    assert rsp.command_deletes_runtime(f"make # a note; it ends here\n(rm -rf {venv})") is not None


def test_a_substitution_or_here_document_does_not_mislead_the_comment_scan(fake_runtime):
    venv = fake_runtime["venv"]
    for command in (
        f"printf %s build\\\n#old; (rm -rf {venv})",  # the shell joins the lines: one word `build#old`
        f"(rm -rf /tmp/b-$(id -u)#old {venv})",
        f"true & rm -rf $(pwd)#x {venv}",
        f"true & echo \"$(grep \" #\" f)\" & rm -rf {venv}",
        f"echo \"$( (ls) \" #\")\" & rm -rf {venv}",
        f"echo \"\\$(\" ' #' & rm -rf {venv}",  # an escaped `$` opens nothing
        f"diff <(ls a)#x b & rm -rf {venv}",
        f"(rm -rf \"$(a & b)\" {venv})",
        f"cat > notes <<EOF\ndon't\nEOF\ntrue & rm -rf {venv}",
        f"cat > notes <<-'E-1' && (rm -rf {venv})\ndon't\n\tE-1",
        f"git commit -m \"$(cat <<'EOF'\ndon't # x\nEOF\n)\" & rm -rf {venv}",
        f"cat <<< a\n(rm -rf {venv})\na",  # a here-string has no body
        f"echo $((1<<n))\ntrue & rm -rf {venv}",  # nor has a shift
    ):
        assert rsp.command_deletes_runtime(command) is not None, command
    for command in (
        f"(ls /tmp)# keep; (rm -rf {venv})",
        f"echo $(ls # it's; (rm -rf {venv})\n)",
        f"cat > notes <<EOF\ndon't\nEOF\nif true; then rm -f /tmp/build.log # keep {venv}\nfi",
        f"cat > clean.sh <<'EOF'\nif true; then rm -rf {venv}; fi\nserver & rm -rf {venv}\nEOF\nchmod +x clean.sh",
        f"cat <<A <<B\nx\nA\n(rm -rf {venv})\nB\n",
    ):
        assert rsp.command_deletes_runtime(command) is None, command


def test_a_shift_is_not_read_as_a_here_document(fake_runtime):
    venv = fake_runtime["venv"]
    body = "cat > notes <<EOF\ndon't\nEOF\n"
    for command in (
        f"echo $((1<<2))\ntrue & rm -rf {venv}\ncat <<EOF\n2\nEOF",  # the operand is a later line of its own
        f"((mask = (1<<EOF)))\n(rm -rf {venv})\n{body}",
        f"echo $((1<<n))\n{body}true & rm -rf {venv}",  # nor does a shift stop the real one from being skipped
        f"echo $(((1)<<2))\ntrue & rm -rf {venv}\n{body}2",
        f"a[1<<n]=x\n{body}true & rm -rf {venv}",
        f"n=$(( $(wc -l <<EOF\ndon't\nEOF\n) + (1<<2) ))\ntrue & rm -rf {venv}\n2",  # but a command in there has one
        f"echo $((1 <(1<<2)))\ntrue & rm -rf {venv}\n2",  # `<(` compares here
        f"strip() {{\nbody=${{1#*<<}}\ntrue & rm -rf {venv}\n}}",
    ):
        assert rsp.command_deletes_runtime(command) is not None, command
    for command in (f"echo $((1<<n))\n{body}if true; then rm -f /tmp/x # keep {venv}\nfi",
                    f"a[1<<n]=x\n{body}if true; then rm -f /tmp/x # keep {venv}\nfi"):
        assert rsp.command_deletes_runtime(command) is None, command


def test_a_here_document_ends_at_the_line_the_shell_ends_it_at(fake_runtime):
    venv = fake_runtime["venv"]
    for word, end in (("'END OF'", "END OF"), ("EOF!", "EOF!"), ("E'O'F", "EOF"), ('E"O"F', "EOF"), ("E\\OF", "EOF"),
                      ("-EOF", "\tEOF")):
        command = f"cat <<{word}\ndon't\n{end}\ntrue & rm -rf {venv}"
        assert rsp.command_deletes_runtime(command) is not None, command
        command = f"cat > clean.sh <<{word}\nif true; then rm -rf {venv}; fi\n{end}\nchmod +x clean.sh"
        assert rsp.command_deletes_runtime(command) is None, command
    for command in (f"x=$(cat <<EOF\ndon't\nEOF)\ntrue & rm -rf {venv}",  # a substitution may close on that line
                    f'x="$(cat <<EOF\ndon\'t\nEOF)" & rm -rf {venv}'):
        assert rsp.command_deletes_runtime(command) is not None, command
    for not_the_end in ("\tEOF", "EOF)"):
        command = f"cat <<EOF\n{not_the_end}\nif true; then rm -rf {venv}; fi\nEOF"
        assert rsp.command_deletes_runtime(command) is None, command


def test_a_long_word_is_read_in_linear_time(fake_runtime):
    started = time.monotonic()
    for command in (f"printf %s {'a' * 100_000} | base64 -d > /tmp/x", "<<a\n" * 40_000, "$(" * 50_000,
                    "".join(f"<<a{n}\n" for n in range(40_000))):
        assert rsp.command_deletes_runtime(command) is None
    assert time.monotonic() - started < 10  # about a minute when every letter starts a new scan


def test_a_find_behind_a_group_is_judged_by_the_runtime_not_by_a_parent_of_it(fake_runtime, tmp_path, monkeypatch):
    venv = fake_runtime["venv"]
    monkeypatch.setenv("HOME", str(tmp_path))  # the runtime lives below home, as by default
    monkeypatch.chdir(tmp_path)
    cleanup = "find {} -maxdepth 1 -name '*.log' -delete"
    wrappers = ("if [ -d ~/logs ]; then {}; fi", "for i in 1; do {}; done", "({})", "{{ {}; }}", "! {}",
                "true & {}", "true & {} &")
    for wrapper in wrappers:
        for root in ("~", "$HOME", str(tmp_path), str(Path(venv).parent)):
            command = wrapper.format(cleanup.format(root))
            assert rsp.command_deletes_runtime(command) is None, command
        for keeps in (f"find ~ -path {venv} -prune -o -name '*.log' -delete", f"find ~ ! -path {venv} -name '*.log' -delete",
                      f"find ~ \\( -path {venv} -prune \\) -o -name '*.log' -delete"):
            command = wrapper.format(keeps)
            assert rsp.command_deletes_runtime(command) is None, command
        for root in (venv, f"{venv}/bin", "~/hermes-agent/venv", f"-L {venv}", f"/tmp/x {venv}"):
            command = wrapper.format(f"find {root} -type f -delete")
            assert rsp.command_deletes_runtime(command) is not None, command
        command = wrapper.format(f"rm -rf {Path(venv).parent}")  # `rm` takes the whole parent with it
        assert rsp.command_deletes_runtime(command) is not None, command
    # A plain `find` is still judged by a parent directory too, `&` at its end or not.
    for command in (cleanup.format("~"), cleanup.format("~") + " &"):
        assert rsp.command_deletes_runtime(command) is not None, command


def test_an_ampersand_leaves_what_was_already_detected(fake_runtime, tmp_path, monkeypatch):
    venv = fake_runtime["venv"]
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(Path(venv).parent)
    for command in (
        f'rm -rf "/tmp/a & b" {venv}',
        f"rm -rf /tmp/a\\&b {venv}",
        f"find {venv} -name 'a&b' -delete",
        f"(make & cd {project}) && rm -rf venv",  # the group's cd never moves the shell that runs rm
        f"rm -f {fake_runtime['exe']} &",
    ):
        assert rsp.command_deletes_runtime(command) is not None, command


def test_the_floor_blocks_a_backgrounded_or_grouped_runtime_delete(fake_runtime, monkeypatch):
    from approval import gate as approval

    monkeypatch.setattr(approval, "_yolo_active", lambda: True)
    for command in (f"true & rm -f {fake_runtime['exe']}", f"(rm -rf {fake_runtime['venv']})",
                    f"if true; then rm -f {fake_runtime['exe']}; fi", "(uv python uninstall 3.11)"):
        assert approval.check_all_command_guards(command, "local").get("approved") is False, command
    assert approval.check_all_command_guards("(ls /tmp) & true", "local").get("approved") is True
