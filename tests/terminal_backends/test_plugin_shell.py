"""Provider-owned launch decisions through the real Bash session runner."""

import subprocess
from pathlib import Path
from tempfile import TemporaryFile

import pytest

from agent import terminal_env_registry
from agent.terminal_env_provider import (
    HostLaunch,
    HostSandbox,
    ProcessHandle,
    ScriptBackend,
    ShellScript,
    TerminalEnvironment,
    TerminalEnvironmentProvider,
)
from terminal_backends.backends import _create_environment
from terminal_backends.environment import env_uses_host_filesystem

pytestmark = pytest.mark.platforms("posix")


class Box(HostSandbox):
    def prefix(self, launch: HostLaunch) -> tuple[str, ...]:
        return ("env", f"BOX_{launch.kind}={int(launch.secret_handoff)}")

    def prepare(self, command: str, cwd: str) -> str:
        return "export BOX_READY=yes; " + command

    def accept_cwd(self, cwd: str) -> bool:
        return Path(cwd).name != "scratch"


def test_registered_sandbox_keeps_shell_exports_off_disk(tmp_path: Path) -> None:
    class Provider(TerminalEnvironmentProvider):
        name = "fixturebox"

        def is_available(self) -> bool:
            return True

        def create_environment(self, *, cwd: str, timeout: int, **kwargs: object) -> TerminalEnvironment:
            return Box().open(cwd=cwd, timeout=timeout, scratch=cwd)

    provider = Provider()
    registry = terminal_env_registry._registry
    previous = registry.snapshot_registration(provider.name)
    registry.register(provider)
    try:
        env = _create_environment(provider.name, "", str(tmp_path), 15)
    finally:
        registry.restore_registration(provider.name, provider, previous)
    try:
        assert not env_uses_host_filesystem(env)
        result = env.execute("mkdir scratch; cd scratch; export TEST_TOKEN=synthetic-value PLAIN=ordinary")
        assert result["cwd"] == str(tmp_path / "scratch") and env.cwd == str(tmp_path)
        reply = env.execute('echo "$BOX_login:$BOX_command:$BOX_READY:$TEST_TOKEN"')
        assert reply["output"].strip() == "1:1:yes:synthetic-value"
        snapshots = "".join(p.read_text() for p in tmp_path.glob("hermes-snap-*.sh"))
        assert "ordinary" in snapshots and "synthetic-value" not in snapshots
        service = env.start_process("check", ["sh", "-c", 'echo "$BOX_service"'])
        assert service.stdout.readline() == b"0\n"
    finally:
        env.cleanup()
    assert not list(tmp_path.glob("hermes-snap-*.sh"))


def test_missing_prefix_never_runs_an_unwrapped_command(tmp_path: Path) -> None:
    class RefusingBox(HostSandbox):
        def prefix(self, launch: HostLaunch) -> tuple[str, ...]:
            return ("env",) if launch.kind == "login" else ()

    shell = RefusingBox().open(cwd=str(tmp_path), timeout=15, scratch=str(tmp_path))
    try:
        with pytest.raises(ValueError, match="prefix"):
            shell.execute("touch unwrapped")
        assert not (tmp_path / "unwrapped").exists()
    finally:
        shell.cleanup()


def test_script_backend_tracks_cwd_and_delivers_stdin(tmp_path: Path) -> None:
    class Transport(ScriptBackend):
        def start(self, request: ShellScript) -> ProcessHandle:
            with TemporaryFile(mode="w+") as source:
                source.write(request.stdin or "")
                source.seek(0)
                return subprocess.Popen(
                    ["bash", "-c", request.script], stdin=source,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                )

    shell = Transport().open(cwd=str(tmp_path), timeout=15, scratch=str(tmp_path))
    try:
        shell.execute("mkdir work; cd work")
        reply = shell.execute('read -r line; echo "$line:$PWD"', stdin_data="example\n")
        assert reply["returncode"] == 0
        assert str(reply["output"]).strip() == f"example:{tmp_path}/work"
    finally:
        shell.cleanup()


def test_rejected_cwd_is_not_saved_as_session_default(tmp_path: Path) -> None:
    from tools.terminal_tool import _resolve_command_cwd, clear_session_cwd, record_session_cwd
    from tools.terminal_tool_result import finalize_foreground_result

    session_key = "test-rejected-cwd-session"
    clear_session_cwd(session_key)
    record_session_cwd(session_key, str(tmp_path))
    shell = Box().open(cwd=str(tmp_path), timeout=15, scratch=str(tmp_path))
    try:
        result = shell.execute("mkdir scratch; cd scratch")
        assert result["cwd"] == str(tmp_path / "scratch")
        assert result["cwd_accepted"] is False
        finalize_foreground_result(
            command="mkdir scratch; cd scratch",
            result=result,
            env=shell,
            env_type="fixturebox",
            effective_task_id="default",
            task_id="default",
            session_id=session_key,
            session_key=session_key,
            workdir=None,
            command_cwd=str(tmp_path),
            approval_note=None,
        )
        next_cwd = _resolve_command_cwd(
            workdir=None, default_cwd=str(tmp_path), session_key=session_key, env_type="fixturebox", env=shell,
        )
        assert next_cwd == str(tmp_path)
    finally:
        shell.cleanup()
        clear_session_cwd(session_key)
