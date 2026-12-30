"""Configured local shells, startup files, and session snapshots.

A bash ``-l -c`` invocation does NOT source ``~/.bashrc``, so tools that
register themselves there (nvm, asdf, pyenv) stay invisible to the
environment snapshot built by ``LocalEnvironment.init_session``.  These
tests verify the config-driven prelude that fixes that.
"""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

from terminal_backends.local import (
    LocalEnvironment,
    _prepend_shell_init,
    _resolve_shell_init_files,
)
from terminal_backends.process_registry import process_registry


class TestResolveShellInitFiles:


    @pytest.mark.platforms("posix")
    def test_auto_sources_profile_before_bashrc(self, tmp_path, monkeypatch):
        """Both files present: profile runs first so PATH exports in
        profile take effect even if bashrc short-circuits on the
        non-interactive ``case $- in *i*) ;; *) return;; esac`` guard.
        """
        profile = tmp_path / ".profile"
        profile.write_text('export FROM_PROFILE=1\n')
        bash_profile = tmp_path / ".bash_profile"
        bash_profile.write_text('export FROM_BASH_PROFILE=1\n')
        bashrc = tmp_path / ".bashrc"
        bashrc.write_text('export FROM_BASHRC=1\n')
        monkeypatch.setenv("HOME", str(tmp_path))

        with patch(
            "terminal_backends.local._read_terminal_shell_init_config",
            return_value=([], True),
        ):
            resolved = _resolve_shell_init_files()
            assert _resolve_shell_init_files("zsh") == []

        assert resolved == [str(profile), str(bash_profile), str(bashrc)]


    def test_missing_explicit_files_are_skipped_silently(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        with patch(
            "terminal_backends.local._read_terminal_shell_init_config",
            return_value=([str(tmp_path / "does-not-exist.sh")], False),
        ):
            resolved = _resolve_shell_init_files()

        assert resolved == []


class TestPrependShellInit:

    def test_prepends_guarded_source_lines(self):
        wrapped = _prepend_shell_init("echo hi", ["/tmp/a.sh", "/tmp/b.sh"])
        assert "echo hi" in wrapped
        # Each file is sourced through a guarded [ -r … ] && . '…' || true
        # pattern so a missing/broken rc can't abort the bootstrap.
        assert "/tmp/a.sh" in wrapped
        assert "/tmp/b.sh" in wrapped
        assert "|| true" in wrapped
        assert "set +e" in wrapped

    def test_escapes_single_quotes(self):
        wrapped = _prepend_shell_init("echo hi", ["/tmp/o'malley.sh"])
        # The path must survive as the shell receives it; embedded single
        # quote is escaped as '\'' rather than breaking the outer quoting.
        assert "o'\\''malley" in wrapped


@pytest.mark.skipif(
    os.environ.get("CI") == "true" and not os.path.isfile("/bin/bash"),
    reason="Requires bash; CI sandbox may strip it.",
)
class TestSnapshotEndToEnd:
    """Spin up a real LocalEnvironment and confirm the snapshot sources
    extra init files."""

    def test_exported_env_changes_persist_between_commands(self, tmp_path):
        env = LocalEnvironment(cwd=str(tmp_path), timeout=15)
        try:
            first = env.execute(
                'export HERMES_STICKY_ENV_PROBE="sticky"; '
                'export PATH="/tmp/hermes-session-bin:$PATH"; '
                'echo "first=$HERMES_STICKY_ENV_PROBE"'
            )
            second = env.execute(
                'echo "second=$HERMES_STICKY_ENV_PROBE"; echo "PATH=$PATH"'
            )
        finally:
            env.cleanup()

        assert first["returncode"] == 0
        assert second["returncode"] == 0
        assert "first=sticky" in first.get("output", "")
        output = second.get("output", "")
        assert "second=sticky" in output
        assert "/tmp/hermes-session-bin" in output


    def test_snapshot_picks_up_init_file_exports(self, tmp_path, monkeypatch):
        init_file = tmp_path / "custom-init.sh"
        init_file.write_text(
            'export HERMES_SHELL_INIT_PROBE="probe-ok"\n'
            'export PATH="/opt/shell-init-probe/bin:$PATH"\n'
        )

        with patch(
            "terminal_backends.local._read_terminal_shell_init_config",
            return_value=([str(init_file)], False),
        ):
            env = LocalEnvironment(cwd=str(tmp_path), timeout=15)
            try:
                result = env.execute(
                    'echo "PROBE=$HERMES_SHELL_INIT_PROBE"; echo "PATH=$PATH"'
                )
            finally:
                env.cleanup()

        output = result.get("output", "")
        assert "PROBE=probe-ok" in output
        assert "/opt/shell-init-probe/bin" in output

    def test_profile_path_export_survives_bashrc_interactive_guard(
        self, tmp_path, monkeypatch
    ):
        """Reproduces the Debian/Ubuntu + ``n``/``nvm`` case.

        Setup:
          - ``~/.bashrc`` starts with ``case $- in *i*) ;; *) return;; esac``
            (the default on Debian/Ubuntu) and would happily export a PATH
            entry below that guard — but never gets there because a
            non-interactive source short-circuits.
          - ``~/.profile`` exports ``$HOME/fake-n/bin`` onto PATH, no guard.

        Expectation: auto-sourced rc list picks up ``~/.profile`` before
        ``~/.bashrc``, so the snapshot ends up with ``fake-n/bin`` on PATH
        even though the bashrc export is silently skipped.
        """
        fake_n_bin = tmp_path / "fake-n" / "bin"
        fake_n_bin.mkdir(parents=True)

        profile = tmp_path / ".profile"
        profile.write_text(
            f'export PATH="{fake_n_bin}:$PATH"\n'
            'export FROM_PROFILE=profile-ok\n'
        )
        bashrc = tmp_path / ".bashrc"
        bashrc.write_text(
            'case $- in\n'
            '    *i*) ;;\n'
            '      *) return;;\n'
            'esac\n'
            'export FROM_BASHRC=bashrc-should-not-appear\n'
        )

        monkeypatch.setenv("HOME", str(tmp_path))

        with patch(
            "terminal_backends.local._read_terminal_shell_init_config",
            return_value=([], True),
        ):
            env = LocalEnvironment(cwd=str(tmp_path), timeout=15)
            try:
                result = env.execute(
                    'echo "PATH=$PATH"; '
                    'echo "FROM_PROFILE=$FROM_PROFILE"; '
                    'echo "FROM_BASHRC=$FROM_BASHRC"'
                )
            finally:
                env.cleanup()

        output = result.get("output", "")
        assert "FROM_PROFILE=profile-ok" in output
        assert str(fake_n_bin) in output
        # bashrc short-circuited on the interactive guard — its export never ran
        assert "FROM_BASHRC=bashrc-should-not-appear" not in output


@pytest.fixture(params=["bash", "zsh"])
def configured_shell(tmp_path, monkeypatch, request):
    shell = request.param
    if not shutil.which(shell):
        pytest.skip(f"{shell} is not installed")
    for name in ("HOME", "ZDOTDIR", "HERMES_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    other = "bash" if shell == "zsh" else "zsh"
    monkeypatch.setenv("SHELL", shutil.which(other) or "/bin/sh")
    (tmp_path / "config.yaml").write_text(
        f"terminal:\n  shell: {shell}\n  shell_init_files: [~/extra.sh]\n"
        "providers:\n  example:\n    key_env: PRIVATE_SETTING\n")
    return shell


@pytest.mark.platforms("posix")
def test_configured_snapshot_preserves_shell_state_and_filters_exports(tmp_path, configured_shell):
    (tmp_path / "extra.sh").write_text(
        "export ORIGINAL=init HERMES_SESSION_ID=ignored Private_Setting_2=ignored\n"
        "export Example_Token='sensitive value' OddName=custom\n"
        "export DATABASE_URL=postgres://u:sensitive@db/app SAFE_URL=https://example.org\n"
        'demo_fn() { echo "$ORIGINAL"; }\n'
        "alias demo_alias='demo_fn'\n"
        'if [ -n "$ZSH_VERSION" ]; then setopt rcquotes; fi\n')
    (tmp_path / ".env").write_text("OddName=custom\n")
    check_shell = ('[[ -n $ZSH_VERSION && -o rcquotes ]]' if configured_shell == "zsh"
                   else '[[ -n $BASH_VERSION ]] && shopt -q expand_aliases')
    env = LocalEnvironment(cwd=str(tmp_path))
    try:
        snapshot = Path(env._snapshot_path)
        for value in ("init", "later"):
            text = snapshot.read_text()
            assert "ignored" not in text and "sensitive" not in text and "OddName" not in text
            assert "https://example.org" in text
            result = env.execute(
                f'{check_shell} && demo_alias; '
                'echo "$Example_Token $OddName $DATABASE_URL"; '
                'export ORIGINAL=later Example_Token="sensitive value" HERMES_RPC_DIR=ignored; '
                'false | true')
            assert result["output"].splitlines() == [value, "sensitive value custom postgres://u:sensitive@db/app"], result
            assert result["returncode"] == 0 and result["pipeline_status"] == [1, 0]
        failed = env.execute("set -o pipefail; false | true")
        assert failed["returncode"] == 1 and failed["pipeline_status"] == [1, 0]
    finally:
        env.cleanup()


@pytest.mark.platforms("posix")
def test_concurrent_writers_restore_one_complete_generation(tmp_path, configured_shell):
    env = LocalEnvironment(cwd=str(tmp_path))
    try:
        def write(index):
            return env.execute(f'export PAIR={index} SERVICE_TOKEN=private-{index}; echo writer-{index}')

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(write, range(8)))
        for i, result in enumerate(results):
            assert result["returncode"] == 0 and result["output"].strip() == f"writer-{i}", result
        assert "private-" not in Path(env._snapshot_path).read_text()
        restored = env.execute('echo "$PAIR $SERVICE_TOKEN"')
        assert restored["output"].strip() in {f"{i} private-{i}" for i in range(8)}, restored
    finally:
        env.cleanup()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("pty", [False, True])
def test_configured_shell_runs_background_commands(tmp_path, configured_shell, pty):
    session = process_registry.spawn_local(
        'if [ -n "$ZSH_VERSION" ]; then echo zsh; elif [ -n "$BASH_VERSION" ]; then echo bash; fi; '
        'if [ -t 1 ]; then echo tty; else echo pipe; fi',
        cwd=str(tmp_path), use_pty=pty, restore_login_path=True)
    result = process_registry.wait(session.id, timeout=30)
    assert result["exit_code"] == 0, result
    assert result["output"].splitlines()[-2:] == [configured_shell, "tty" if pty else "pipe"], result
