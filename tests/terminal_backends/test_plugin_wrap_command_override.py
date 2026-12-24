"""Terminal plugins that override ``_wrap_command`` keep running commands."""

import pytest

from terminal_backends.local import LocalEnvironment


class _OldOverride(LocalEnvironment):
    """The signature plugins were written against before ``cwd_fallback`` was added."""

    def _wrap_command(self, command, cwd):
        return super()._wrap_command(command, cwd)


class _KwargsOverride(LocalEnvironment):
    def _wrap_command(self, command, cwd, **kwargs):
        return super()._wrap_command(command, cwd, **kwargs)


@pytest.mark.parametrize("env_class", [_OldOverride, _KwargsOverride])
@pytest.mark.parametrize("allow_cwd_fallback", [False, True])
def test_override_runs_commands_and_keeps_cd(tmp_path, env_class, allow_cwd_fallback):
    (tmp_path / "sub").mkdir()
    env = env_class(cwd=str(tmp_path), timeout=30)
    try:
        moved = env.execute("cd sub && echo moved", allow_cwd_fallback=allow_cwd_fallback)
        after = env.execute("basename \"$PWD\"", allow_cwd_fallback=allow_cwd_fallback)
    finally:
        env.cleanup()
    assert (moved["returncode"], moved["output"].strip()) == (0, "moved")
    assert (after["returncode"], after["output"].strip()) == (0, "sub")


def test_override_that_takes_the_flag_still_recovers_from_a_deleted_directory(tmp_path):
    gone = tmp_path / "gone"
    gone.mkdir()
    env = _KwargsOverride(cwd=str(gone), timeout=30)
    try:
        gone.rmdir()
        result = env.execute("echo ok", allow_cwd_fallback=True)
    finally:
        env.cleanup()
    assert result["returncode"] == 0
    assert result["cwd_fallback"]["used"] == str(tmp_path.resolve())
