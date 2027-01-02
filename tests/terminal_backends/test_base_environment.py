"""Tests for BaseEnvironment unified execution model.

Tests _wrap_command(), _parse_cwd_marker(), _embed_stdin_heredoc(),
init_session() failure handling, and the CWD marker contract.
"""

import os
import shutil
from unittest.mock import MagicMock

import pytest

from terminal_backends import sudo as terminal_tool_sudo
from terminal_backends.environment import BaseEnvironment
from terminal_backends.environment_output import _BoundedOutputCollector


class _TestableEnv(BaseEnvironment):
    """Concrete subclass for testing base class methods."""

    _passwordless_sudo_probe_supported = True

    def __init__(self, cwd="/tmp", timeout=10):
        super().__init__(cwd=cwd, timeout=timeout)

    def _run_bash(self, cmd_string, *, login=False, timeout=120, stdin_data=None):
        raise NotImplementedError("Use mock")

    def cleanup(self):
        pass


def test_prepare_command_uses_selected_environment_for_nopasswd(monkeypatch):
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    env = _TestableEnv()
    monkeypatch.setattr(env, "_sudo_nopasswd_works", lambda: True)

    def _fail_prompt(*_args, **_kwargs):
        raise AssertionError("interactive sudo prompt should not run for NOPASSWD")

    monkeypatch.setattr(terminal_tool_sudo, "_prompt_for_sudo_password", _fail_prompt)

    assert env._prepare_command("sudo true") == ("sudo true", None)


@pytest.mark.parametrize(
    ("supported", "returncode", "expected", "probed"),
    [(True, 0, True, True), (True, 1, False, True), (False, 0, False, False)],
)
def test_nopasswd_probe_runs_sudo_n_inside_backend_only_when_supported(
    monkeypatch, supported, returncode, expected, probed
):
    env = _TestableEnv()
    env._passwordless_sudo_probe_supported = supported
    run = MagicMock(return_value=object())
    monkeypatch.setattr(env, "_run_bash", run)
    monkeypatch.setattr(env, "_wait_for_process", MagicMock(return_value={"returncode": returncode}))

    assert env._sudo_nopasswd_works() is expected
    assert run.called is probed
    if probed:
        assert run.call_args.args[0] == "sudo -n true"


# Stands in for sudo with a password: each password it reads is one authentication (logged), and
# like sudo with no terminal its timestamp is keyed by the parent process (``timestamp_type=tty``).
_COUNTING_SUDO = """#!/bin/sh
log="$(dirname "$0")/auth.log"; ts="$(dirname "$0")/ts.$PPID"; k=0; v=0; s=0
while :; do case "$1" in
  -n) echo "sudo: a password is required" >&2; exit 1 ;;
  -A) echo "sudo: no askpass program specified" >&2; exit 1 ;;
  -k) k=1; shift ;; -v) v=1; shift ;; -S) s=1; shift ;; -p) shift 2 ;; *) break ;;
esac; done
if [ "$k" = 1 ] || [ ! -e "$ts" ]; then
  [ "$s" = 1 ] || { echo "sudo: a terminal is required to read the password" >&2; exit 1; }
  IFS= read -r pw; echo "$pw" >> "$log"
  [ "$pw" = right ] || { printf 'Sorry, try again.\\nsudo: 1 incorrect password attempt\\n' >&2; exit 1; }
  [ "$k" = 1 ] || : > "$ts"
fi
[ "$v" = 1 ] && exit 0
exec "$@"
"""


@pytest.mark.platforms("posix")
def test_prompted_sudo_password_authenticates_once_in_real_local_backend(tmp_path, monkeypatch):
    """One typed password is one authentication: a check before the command (``sudo -v``) runs
    in another shell, so the command could not reuse its timestamp and a PAM factor (U2F, Duo,
    fingerprint) would ask twice. A typo is still caught from the command's own rejection."""
    from terminal_backends.local import LocalEnvironment
    from tools import terminal_tool
    from tools.terminal_tool_result import _sudo_annotations

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sudo").write_text(_COUNTING_SUDO, encoding="utf-8")
    (bin_dir / "sudo").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    assert shutil.which("sudo") == str(bin_dir / "sudo")  # never a host sudo
    # The backend's login shell rebuilds PATH from the host profile (macOS /etc/profile runs
    # path_helper, which puts /usr/bin first, so a CI runner's passwordless sudo won), then
    # sources ~/.profile: put the shim first there, the way a user's own profile orders tools.
    home = tmp_path / "home"
    home.mkdir()
    (home / ".profile").write_text(f'PATH="{bin_dir}:$PATH"; export PATH\n', encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    terminal_tool_sudo._reset_cached_sudo_passwords()
    answers = iter(["right", "typo"])
    terminal_tool.set_sudo_password_callback(lambda: next(answers))
    env = LocalEnvironment(cwd=str(tmp_path), timeout=10)
    env._sudo_askpass_ok = False
    log = bin_dir / "auth.log"
    try:
        assert env.execute("sudo echo ok")["output"].strip() == "ok"
        assert log.read_text().splitlines() == ["right"]

        terminal_tool_sudo._reset_cached_sudo_passwords()
        for ts in bin_dir.glob("ts.*"):
            ts.unlink()
        result = env.execute("sudo echo ok")
        output, auth_failed, cache_cleared = _sudo_annotations("sudo echo ok", result["output"], "local")
        assert log.read_text().splitlines() == ["right", "typo"]
        assert (result["returncode"], auth_failed, cache_cleared) == (1, True, True)
        assert "Sudo authentication failed" in output
        assert terminal_tool_sudo._get_cached_sudo_password() == ""
    finally:
        terminal_tool.set_sudo_password_callback(None)
        terminal_tool_sudo._reset_cached_sudo_passwords()
        env.cleanup()


class TestBoundedOutputCollector:
    def test_large_stream_retains_bounded_head_and_tail(self):
        collector = _BoundedOutputCollector(1_000)
        collector.append("HEAD-SENTINEL\n")
        for _ in range(2_000):
            collector.append("x" * 4_096)
        collector.append("\nTAIL-SENTINEL")

        rendered = collector.render()

        assert collector.total_chars > 8_000_000
        assert collector.buffered_chars <= 1_000
        assert len(rendered) <= 1_000
        assert rendered.startswith("HEAD-SENTINEL")
        assert rendered.endswith("TAIL-SENTINEL")
        assert "[OUTPUT TRUNCATED" in rendered


    def test_required_status_suffix_stays_inside_limit(self):
        collector = _BoundedOutputCollector(120)
        collector.append("A" * 10_000)

        rendered = collector.render(suffix="\n[Command timed out after 1s]")

        assert len(rendered) <= 120
        assert rendered.endswith("[Command timed out after 1s]")
        assert "[OUTPUT TRUNCATED" in rendered




@pytest.mark.platforms("posix")
@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_bare_git_commit_aborts_instead_of_opening_the_inherited_editor(tmp_path, monkeypatch):
    """With no tty an inherited ``GIT_EDITOR`` hangs until the tool times out; an editor named on the command still wins,
    and one exported by an earlier command cannot bring the hang back."""
    from terminal_backends.local import LocalEnvironment

    repo = tmp_path / "repo"
    repo.mkdir()
    marker = tmp_path / "editor-ran"
    editor = tmp_path / "editor"
    editor.write_text(f"#!/bin/sh\ntouch '{marker}'\n", encoding="utf-8")
    editor.chmod(0o755)
    monkeypatch.setenv("GIT_EDITOR", str(editor))
    env = LocalEnvironment(cwd=str(repo), timeout=20)
    git = "git -c user.email=a@b.invalid -c user.name=a"
    try:
        env.execute(f"git init -q; echo x > f; git add f; export GIT_EDITOR='{editor}'")
        result = env.execute(f"{git} commit 2>&1; echo PROMPT=$GIT_TERMINAL_PROMPT")
        assert "problem with the editor" in result["output"] and "PROMPT=0" in result["output"]
        assert not marker.exists()
        env.execute(f"GIT_EDITOR='sed -i.bak 1s/^/msg/' {git} commit -q")
        assert env.execute("git log --format=%s")["output"].strip() == "msg"
        head = env.execute("git rev-parse HEAD")["output"]
        assert env.execute(f"{git} rebase -i --root 2>&1")["returncode"] != 0  # an unread plan is never approved
        assert env.execute("git rev-parse HEAD")["output"] == head
    finally:
        env.cleanup()


@pytest.mark.platforms("posix")
@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("choice", ["GIT_EDITOR", "EDITOR", "TERM=dumb VISUAL=vim EDITOR", "core.editor", "-c"])
def test_a_do_nothing_editor_the_user_chose_still_amends(tmp_path, monkeypatch, choice):
    """Unattended git setups name ``true`` in any of git's places; those commands must not start failing. A real
    editor in the same place is refused."""
    from terminal_backends.local import LocalEnvironment

    for name in ("GIT_EDITOR", "GIT_SEQUENCE_EDITOR", "VISUAL", "EDITOR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "none"))
    env = LocalEnvironment(cwd=str(tmp_path), timeout=20)
    git = "git -c user.email=a@b.invalid -c user.name=a"
    try:
        env.execute(f"git init -q; for n in 1 2 3; do echo $n > f; git add f; {git} commit -qm $n; done; echo y > f; git add f")
        for editor, ok in (("vim", False), ("true", True)):
            setup, flag = {"-c": ("", f"-c core.editor={editor}"), "core.editor": (f"git config core.editor {editor}; ", "")}.get(
                choice, (f"export {choice}={editor}; ", ""))
            result = env.execute(f"{setup}{git} {flag} commit --amend -q")
            assert (result["returncode"] == 0) is ok, result["output"]
        plan = env.execute(f"{git} {flag} rebase -q -i --autosquash HEAD~2")
        assert plan["returncode"] == 0, plan["output"]  # git reads the plan editor from the same choice
    finally:
        env.cleanup()


@pytest.mark.platforms("posix")
@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("via_env", [False, True])
def test_a_profiles_git_editor_does_not_bring_the_hang_back_in_the_background(tmp_path, monkeypatch, via_env):
    """Background shells are login shells: ``export GIT_EDITOR=vim`` in a profile runs after the inherited environment."""
    from terminal_backends.local import LocalEnvironment
    from terminal_backends.process_registry import ProcessRegistry
    from tests.waiting import wait_until

    (tmp_path / "ed").write_text(f"#!/bin/sh\ntouch {tmp_path}/opened\nsleep 30\n")
    (tmp_path / "ed").chmod(0o755)
    for name in (".bash_profile", ".bashrc", ".profile"):
        (tmp_path / name).write_text(f"export GIT_EDITOR={tmp_path}/ed\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SHELL", "/bin/bash")
    registry, env = ProcessRegistry(), LocalEnvironment(cwd=str(tmp_path), timeout=20)
    command = "git init -q r; cd r; echo x > f; git add f; git -c user.email=a@b.invalid -c user.name=a commit"
    try:
        session = (registry.spawn_via_env(env, command, cwd=str(tmp_path)) if via_env
                   else registry.spawn_local(command, cwd=str(tmp_path)))
        wait_until(lambda: session.exited, timeout=20)
        assert session.exit_code != 0
        assert not (tmp_path / "opened").exists()
    finally:
        registry.kill_all()
        env.cleanup()


class TestAtomicSnapshotWrite:
    """Regression for #38249: concurrent terminal calls in one session both
    source AND rewrite the shared env snapshot. A non-atomic ``export -p >
    snap`` truncates-then-writes in place, so a concurrent ``source snap`` can
    read a half-written file and embed ``declare -x``/``export`` fragments into
    PATH, breaking ``ls``/``git``/``tr`` with command-not-found. The write must
    assemble in a temp file and ``mv -f`` it into place (mv is atomic on POSIX
    same-fs), so a reader sees the old-or-new complete file, never a torn one.
    """

    def test_wrap_command_uses_atomic_temp_then_mv(self):
        env = _TestableEnv()
        env._snapshot_ready = True
        wrapped = env._wrap_command("echo hi", "/tmp")
        # Env dump goes to a temp file (``>|``: noclobber must not refuse mktemp's file), not the live snapshot.
        assert "export -p" in wrapped and '>| "$__hermes_snap_tmp"' in wrapped
        assert ".tmp." in wrapped
        # Then an atomic rename onto the real snapshot path.
        assert "mv -f " in wrapped
        # The env-dump must NOT write the live snapshot in place (the bug).
        snap = env._snapshot_path
        for redirect in ("> ", ">| "):
            assert f"{redirect}{snap} " not in wrapped
            assert f"{redirect}'{snap}'" not in wrapped
            assert f"{redirect}{snap}\n" not in wrapped

    def test_temp_path_uses_mktemp_not_pid_variables(self):
        """The temp name MUST be allocated by ``mktemp`` — never ``$$`` (in
        ``&``-launched concurrent subshells it stays the parent shell's PID, so
        two writers would pick the same temp name and publish a torn file) and
        never ``$BASHPID`` (macOS ships bash 3.2, which lacks it — the name
        expands empty, collapsing every writer onto one temp path and
        reopening the #38249 race).  Regression for PR #54314."""
        env = _TestableEnv()
        env._snapshot_ready = True
        wrapped = env._wrap_command("echo hi", "/tmp")
        assert "mktemp " in wrapped
        assert ".tmp.XXXXXXXXXX" in wrapped
        assert "$BASHPID" not in wrapped
        # The bare $$ temp form must be gone.
        assert ".tmp.$$" not in wrapped


    def test_init_session_bootstrap_also_atomic_and_mktemp(self):
        """The init_session bootstrap (first snapshot write) is the same shared
        file a concurrent command could source — it must be atomic and use
        ``mktemp`` too (no ``$BASHPID``: absent on macOS bash 3.2)."""
        env = _TestableEnv()
        captured = {}

        def fake_run_bash(cmd_string, *, login=False, timeout=120, stdin_data=None):
            captured.setdefault("cmd", cmd_string)  # only the bootstrap; ignore the failure-path probe
            raise RuntimeError("stop after capture")

        env._run_bash = fake_run_bash  # type: ignore[assignment]
        try:
            env.init_session()
        except Exception:
            pass
        boot = captured.get("cmd", "")
        assert ".tmp." in boot and "mv -f " in boot, boot
        assert "mktemp " in boot
        assert "$BASHPID" not in boot
        assert ".tmp.$$" not in boot






@pytest.mark.platforms("posix")
class TestSnapshotFileModes:
    """Snapshot metadata files are private without changing user command umask."""

    def test_snapshot_and_cwd_files_are_0600(self, tmp_path):
        import os
        from pathlib import Path
        import shutil
        import stat
        import subprocess
        bash = shutil.which("bash")
        if not bash:
            import pytest
            pytest.skip("bash required")

        class ExecutableEnv(BaseEnvironment):
            def __init__(self, temp_dir):
                self._temp_dir = str(temp_dir)
                super().__init__(cwd=str(temp_dir), timeout=10)

            def get_temp_dir(self):
                return self._temp_dir

            def _run_bash(self, cmd_string, *, login=False, timeout=120, stdin_data=None):
                proc = subprocess.Popen(
                    [bash, "-lc", cmd_string],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    text=True,
                    cwd=self.cwd,
                )
                proc.communicate(timeout=timeout)
                return proc

            def cleanup(self):
                pass

        old_umask = os.umask(0o022)
        try:
            env = ExecutableEnv(tmp_path)
            env.init_session()

            user_file = tmp_path / "user-created.txt"
            env.execute(f"touch {user_file}")

            assert stat.S_IMODE(user_file.stat().st_mode) == 0o644
            assert stat.S_IMODE(Path(env._snapshot_path).stat().st_mode) == 0o600
            # The cwd temp file is no longer written (cwd travels via the
            # stdout marker for every backend) — nothing to leak on disk.
            assert not Path(env._cwd_file).exists()
        finally:
            os.umask(old_umask)


class TestExtractCwdFromOutput:
    def test_happy_path(self):
        env = _TestableEnv()
        marker = env._cwd_marker
        result = {
            "output": f"hello\n{marker}/home/user{marker}\n",
        }
        env._update_cwd(result)

        assert env.cwd == "/home/user"
        assert marker not in result["output"]




class TestEmbedStdinHeredoc:

    def test_unique_delimiter_each_call(self):
        r1 = BaseEnvironment._embed_stdin_heredoc("cat", "data")
        r2 = BaseEnvironment._embed_stdin_heredoc("cat", "data")

        # Extract delimiters
        d1 = r1.split("'")[1]
        d2 = r2.split("'")[1]
        assert d1 != d2  # UUID-based, should be unique

    def test_compound_command_receives_stdin_as_a_group(self):
        import shutil
        import subprocess

        import pytest

        bash = shutil.which("bash")
        if bash is None:
            pytest.skip("bash required")

        command = BaseEnvironment._embed_stdin_heredoc(
            'IFS= read -r first; IFS= read -r second; '
            'printf \'<%s|%s>\' "$first" "$second"',
            "alpha\nbeta",
        )

        result = subprocess.run(
            [bash, "-c", command],
            check=True,
            capture_output=True,
            text=True,
        )

        assert result.stdout == "<alpha|beta>"


class TestInitSessionFailure:
    def test_snapshot_ready_false_on_failure(self):
        env = _TestableEnv()

        def failing_run_bash(*args, **kwargs):
            raise RuntimeError("bash not found")

        env._run_bash = failing_run_bash
        env.init_session()

        assert env._snapshot_ready is False


    def test_prefer_nonlogin_when_login_bash_is_dead(self):
        """Login snapshot failure + working non-login probe → don't use bash -l."""
        env = _TestableEnv()

        def mock_run_bash(cmd, *, login=False, timeout=120, stdin_data=None):
            mock = MagicMock()
            mock.poll.return_value = 0
            mock.stdout = iter([])
            if login:
                mock.returncode = 1
            else:
                mock.returncode = 0
            return mock

        env._run_bash = mock_run_bash
        env.init_session()

        assert env._snapshot_ready is False
        assert env._prefer_nonlogin is True

        calls = []

        def track_run_bash(cmd, *, login=False, timeout=120, stdin_data=None):
            calls.append({"login": login})
            mock = MagicMock()
            mock.poll.return_value = 0
            mock.returncode = 0
            mock.stdout = iter([])
            return mock

        env._run_bash = track_run_bash
        env.execute("echo test")

        assert calls[0]["login"] is False

    def test_hung_login_bash_falls_back_to_nonlogin(self, monkeypatch):
        """A login shell that uses up the whole startup limit is unusable, not retryable."""
        env = _TestableEnv()
        monkeypatch.setattr(env, "_run_bash", lambda cmd, *, login=False, **kwargs: login)
        monkeypatch.setattr(env, "_wait_for_process", lambda login, **kwargs: (
            {"output": "", "returncode": 124, "hermes_timed_out": True} if login else {"output": "", "returncode": 0}))

        env.init_session()

        assert env._snapshot_ready is False
        assert env._prefer_nonlogin is True
        assert env._init_session_transient_result is None


class TestCwdMarker:

    def test_unique_per_instance(self):
        env1 = _TestableEnv()
        env2 = _TestableEnv()
        assert env1._cwd_marker != env2._cwd_marker


class TestSanitizeTaskIdForPath:
    """sanitize_task_id_for_path must yield mountable, collision-free segments.

    A raw task id like ``session:agent:main:telegram:dm:12345`` used as a
    sandbox directory name made docker -v split the bind-mount on the embedded
    colons and the daemon rejected it with "invalid mode" / exit 125 (#92414).
    The helper is shared by every backend that builds host paths from task_id
    (docker persistent sandboxes, singularity overlays), fixing the class once.
    """

    def test_docker_unsafe_characters_are_replaced(self):
        from terminal_backends.path_utils import sanitize_task_id_for_path

        out = sanitize_task_id_for_path("session:agent:main:telegram:dm:12345")
        assert ":" not in out
        assert "/" not in out and "\\" not in out

    def test_safe_ids_pass_through_verbatim(self):
        """Existing sandboxes keep resolving to their current directory."""
        from terminal_backends.path_utils import sanitize_task_id_for_path

        for value in ("default", "task-01.abc_def", "astropy__astropy-12907"):
            assert sanitize_task_id_for_path(value) == value

    def test_deterministic_and_collision_free_for_distinct_inputs(self):
        from terminal_backends.path_utils import sanitize_task_id_for_path

        assert sanitize_task_id_for_path("a:b") == sanitize_task_id_for_path("a:b")
        # substitution alone is not injective — the digest must disambiguate
        assert sanitize_task_id_for_path("a:b") != sanitize_task_id_for_path("a_b")
        assert sanitize_task_id_for_path("!!!") != sanitize_task_id_for_path("@@@")

    def test_empty_and_traversal_inputs_are_neutralized(self):
        from terminal_backends.path_utils import sanitize_task_id_for_path

        assert sanitize_task_id_for_path("") == "default"
        for value in (".", "..", "../../etc", "..\\..\\escape"):
            out = sanitize_task_id_for_path(value)
            assert out not in {".", ".."}
            assert "/" not in out and "\\" not in out

    def test_oversized_input_truncates_with_unique_digest(self):
        from terminal_backends.path_utils import (
            _SANDBOX_DIR_MAX_LEN,
            sanitize_task_id_for_path,
        )

        long_a = "a" * 300 + ":1"
        long_b = "a" * 300 + ":2"
        out_a = sanitize_task_id_for_path(long_a)
        out_b = sanitize_task_id_for_path(long_b)
        assert len(out_a) <= _SANDBOX_DIR_MAX_LEN
        assert ":" not in out_a
        assert out_a != out_b


def test_a_cancelled_login_does_not_reuse_an_old_nonlogin_fallback(monkeypatch):
    env = _TestableEnv()
    env._prefer_nonlogin = True
    monkeypatch.setattr(env, "_run_bash", MagicMock(return_value=object()))
    interrupted = {"returncode": 130, "hermes_interrupted": True}
    monkeypatch.setattr(env, "_wait_for_process", MagicMock(return_value=interrupted))
    env.init_session()
    assert env._init_session_transient_result == interrupted
    assert not env._snapshot_ready and not env._prefer_nonlogin
