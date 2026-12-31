"""Tests for terminal_backends/process_registry.py env temp-dir resolution."""

from terminal_backends.process_registry import ProcessRegistry


def test_env_temp_dir_fallback_is_posix():
    """The temp-dir fallback must stay POSIX: a Windows host path is
    meaningless inside a remote shell; a Windows env's own forward-slash
    drive answer is authoritative and kept."""
    class WindowsEnv:
        is_local = True

        def get_temp_dir(self):
            return "C:/Users/x/.hermes/cache/terminal"

    class BareEnv:
        def execute(self, command, **kwargs):
            return {"output": ""}

    class RaisingEnv:
        def get_temp_dir(self):
            raise RuntimeError("no temp")

    resolve = ProcessRegistry._env_temp_dir
    assert resolve(WindowsEnv()) == "C:/Users/x/.hermes/cache/terminal"
    assert resolve(BareEnv()) == "/tmp"
    assert resolve(RaisingEnv()) == "/tmp"
