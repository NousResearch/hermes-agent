"""macOS has no ``sha256sum``, only Perl's ``shasum``, which prints locale warnings before the digest."""
import subprocess
import sys

import pytest

from terminal_backends.device import DeviceEnvironment
from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ExecuteResult, ShellFileOperations

pytestmark = pytest.mark.platforms("posix")


@pytest.fixture
def run_like_a_mac(tmp_path):
    """Run a command where the only hashing program is ``shasum``, in a locale the machine lacks."""
    programs = tmp_path / "bin"
    programs.mkdir()
    shasum = programs / "shasum"
    shasum.write_text(f"#!{sys.executable}\n"
                      "import hashlib, os, sys\n"
                      "if os.environ.get('LC_ALL') != 'C':\n"
                      "    print('perl: warning: Setting locale failed.', flush=True)\n"
                      "assert sys.argv[1:3] == ['-a', '256']\n"
                      "print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest(), ' -')\n", encoding="utf-8")
    shasum.chmod(0o755)

    def run(command):
        return subprocess.run(["/bin/sh", "-c", command], env={"PATH": str(programs), "LC_ALL": "xx_YY.UTF-8"},
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False, timeout=30)
    return run


def test_a_written_file_is_verified(tmp_path, run_like_a_mac, monkeypatch):
    ops = ShellFileOperations(LocalEnvironment(str(tmp_path)), cwd=str(tmp_path))
    monkeypatch.setattr(ops, "_native_read_enabled", lambda: False)

    def execute(command, *args, **kwargs):
        done = run_like_a_mac(command)
        return ExecuteResult(stdout=done.stdout, exit_code=done.returncode)

    monkeypatch.setattr(ops, "_exec", execute)
    target = tmp_path / "a file.txt"
    target.write_bytes(b"saved")
    assert ops._verify_written_hash(str(target), b"saved") == (True, None)
    verified, error = ops._verify_written_hash(str(target), b"something else")
    assert verified is False and "verification failed" in error.error


def test_a_large_file_on_the_users_mac_is_verified(tmp_path, run_like_a_mac, monkeypatch):
    device = object.__new__(DeviceEnvironment)

    def execute(command, **kwargs):
        done = run_like_a_mac(command)
        return {"output": done.stdout, "returncode": done.returncode}

    monkeypatch.setattr(device, "execute", execute, raising=False)
    target = tmp_path / "large.txt"
    target.write_bytes(b"whole")
    assert device.fetch_file_chunks(str(target), 5, prefix=b"whole") == b"whole"
