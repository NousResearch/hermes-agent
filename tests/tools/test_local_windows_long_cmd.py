"""Regression test for #161650: long Windows bash commands avoid -c 8192-char truncation."""

from types import SimpleNamespace

from tools.environments import local as local_env


def test_run_bash_uses_temp_script_for_long_windows_command(tmp_path, monkeypatch):
    monkeypatch.setattr(local_env, "_IS_WINDOWS", True)
    monkeypatch.setattr(local_env, "_find_bash", lambda: "C:/Program Files/Git/bin/bash.exe")
    monkeypatch.setattr(local_env, "_make_run_env", lambda env: dict(env))

    seen = {}

    class FakeProc:
        pid = 1234

    def fake_popen(args, **kwargs):
        seen["args"] = list(args)
        return FakeProc()

    monkeypatch.setattr(local_env.subprocess, "Popen", fake_popen)

    env = local_env.LocalEnvironment.__new__(local_env.LocalEnvironment)
    env.env = {}
    env.cwd = str(tmp_path)
    env._spawn_cwd = lambda: str(tmp_path)

    long_cmd = "echo " + ("x" * 5000)
    env._run_bash(long_cmd)

    assert "-c" not in seen["args"]
    assert seen["args"][-1].endswith(".sh")
