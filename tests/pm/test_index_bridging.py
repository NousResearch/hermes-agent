"""Mirrored and air-gapped networks configure indexes through pip or uv; PM forwards
exactly that into uv while still refusing every other ambient uv setting."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from pm.environment import (
    PythonEnvironment,
    _base_environment,
    _registries_in_lock_text,
    classify_uv_failure,
    lockfile_registries,
)
from pm.package import InstallError


@pytest.fixture
def clean_index_env(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith(("UV_", "PIP_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("PIP_CONFIG_FILE", os.devnull)
    return tmp_path


def test_pip_index_reaches_uv_but_ambient_uv_selection_does_not(clean_index_env, monkeypatch):
    monkeypatch.setenv("PIP_INDEX_URL", "https://mirror.example/simple")
    monkeypatch.setenv("PIP_TRUSTED_HOST", "mirror.example")
    monkeypatch.setenv("UV_HTTP_TIMEOUT", "300")
    monkeypatch.setenv("UV_INDEX_CORP_PASSWORD", "s3cret")
    monkeypatch.setenv("UV_PYTHON", "/poison/python")
    monkeypatch.setenv("UV_CACHE_DIR", "/poison/cache")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/poison/venv")

    env = _base_environment()

    assert env["UV_INDEX_URL"] == "https://mirror.example/simple"
    assert env["UV_INSECURE_HOST"] == "mirror.example"
    assert env["UV_HTTP_TIMEOUT"] == "300"
    assert env["UV_INDEX_CORP_PASSWORD"] == "s3cret"
    assert not {"UV_PYTHON", "UV_CACHE_DIR", "UV_PROJECT_ENVIRONMENT"} & env.keys()


@pytest.mark.parametrize("no_config", [False, True])
def test_download_tuning_reaches_child_without_overriding_pm_paths(clean_index_env, monkeypatch, no_config):
    tmp_path = clean_index_env
    settings = {
        "UV_CONCURRENT_DOWNLOADS": "2",
        "UV_HTTP_RETRIES": "7",
        "UV_HTTP_TIMEOUT": "900",
        "UV_INDEX_URL": "https://mirror.example/simple",
        "UV_PYTHON": "/unwanted/python",
        "UV_PROJECT_ENVIRONMENT": "/unwanted/venv",
        "UV_CACHE_DIR": "/unwanted/cache",
        "UV_NO_SYNC": "1",
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    probe = tmp_path / "child_environment.py"
    probe.write_text(
        "import json, os\n"
        "print(json.dumps({k: v for k, v in os.environ.items() if k.startswith('UV_')}))\n",
        encoding="utf-8",
    )
    environment = PythonEnvironment(
        uv=Path(sys.executable),
        python=Path(sys.executable),
        destination=tmp_path / "venv",
        cache=tmp_path / "cache",
        env=_base_environment(),
        no_config=no_config,
    )

    # A real child inspects the environment handed to the uv boundary (#148262),
    # without downloading packages or relying on the host's uv installation.
    result = environment._run([str(probe)], cwd=tmp_path, timeout=10)

    assert result.returncode == 0, result.stderr
    child = json.loads(result.stdout)
    assert child["UV_CONCURRENT_DOWNLOADS"] == "2"
    assert child["UV_HTTP_RETRIES"] == "7"
    assert child["UV_HTTP_TIMEOUT"] == "900"
    assert child["UV_PYTHON"] == str(environment.python)
    assert child["UV_PROJECT_ENVIRONMENT"] == str(environment.destination)
    assert child["UV_CACHE_DIR"] == str(environment.cache)
    assert "UV_NO_SYNC" not in child
    if no_config:
        assert "UV_INDEX_URL" not in child
    else:
        assert child["UV_INDEX_URL"] == settings["UV_INDEX_URL"]


def test_pip_conf_is_bridged_only_when_uv_has_no_index(clean_index_env, monkeypatch):
    pip_conf = clean_index_env / "pip.conf"
    # Percent-encoded credentials: pip reads its config raw, so must the bridge.
    pip_conf.write_text("[global]\nindex-url = https://user:p%40ss@mirror.example/simple\n", encoding="utf-8")
    monkeypatch.setenv("PIP_CONFIG_FILE", str(pip_conf))

    assert _base_environment()["UV_INDEX_URL"] == "https://user:p%40ss@mirror.example/simple"

    monkeypatch.setenv("UV_DEFAULT_INDEX", "https://explicit.example/simple")
    env = _base_environment()
    assert env["UV_DEFAULT_INDEX"] == "https://explicit.example/simple"
    assert "UV_INDEX_URL" not in env


def test_streamed_runs_do_not_request_uv_debug_output(tmp_path, monkeypatch):
    import io
    from pm import environment

    monkeypatch.setenv("HERMES_VERBOSE", "1")

    seen: list[list[str]] = []
    kwargs_seen: list[dict] = []

    def record(command, **kwargs):
        seen.append(command)
        kwargs_seen.append(kwargs)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(environment, "_run_streaming", record)
    PythonEnvironment(uv=tmp_path / "uv", python=tmp_path / "python", destination=tmp_path / "venv",
                      cache=tmp_path / "cache", env={}, output=io.StringIO())._run(["sync"], cwd=tmp_path, timeout=5)
    (command,), (kwargs,) = seen, kwargs_seen
    # Verbose only where the build backend speaks; uv's own DEBUG stays silent.
    assert "--verbose" in command and kwargs["env"]["RUST_LOG"] == "uv_build_frontend=debug"


def test_uv_timeout_names_the_mirror_knobs(tmp_path, monkeypatch):
    def stall(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", stall)
    environment = PythonEnvironment(uv=tmp_path / "uv", python=tmp_path / "python",
                                    destination=tmp_path / "venv", cache=tmp_path / "cache", env={})
    with pytest.raises(InstallError, match="UV_INDEX_URL") as info:
        environment._run(["sync"], cwd=tmp_path, timeout=7)
    assert "timed out after 7s" in str(info.value)


def _recording_uv(directory: Path, record: Path) -> Path:
    """uv stand-in that appends one JSON row per invocation.

    A ``#!`` script is not a Win32 image (WinError 193). Windows gets a
    ``.bat`` shim, which CreateProcess hands to cmd; POSIX keeps the shebang.
    """
    body = "\n".join([
        "import json, os, sys",
        "from pathlib import Path",
        "row = {",
        "    'args': sys.argv[1:],",
        "    'UV_INDEX_URL': os.environ.get('UV_INDEX_URL'),",
        "    'UV_DEFAULT_INDEX': os.environ.get('UV_DEFAULT_INDEX'),",
        "    'UV_HTTP_TIMEOUT': os.environ.get('UV_HTTP_TIMEOUT'),",
        "    'UV_INDEX': os.environ.get('UV_INDEX'),",
        "}",
        f"Path({str(record)!r}).open('a', encoding='utf-8').write(json.dumps(row) + '\\n')",
        # check_lock tries an offline pass first; fail it so the online --index run happens.
        "sys.exit(1 if '--offline' in sys.argv[1:] else 0)",
        "",
    ])
    if sys.platform == "win32":
        script = directory / "record_uv.py"
        script.write_text(body, encoding="utf-8")
        bat = directory / "uv.bat"
        bat.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        return bat
    exe = directory / "uv"
    exe.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    exe.chmod(0o755)
    return exe


def _index_args(args: list[str]) -> list[str]:
    return [args[i + 1] for i, token in enumerate(args[:-1]) if token == "--index"]


def test_lock_verification_keeps_the_recorded_registry(clean_index_env, tmp_path, monkeypatch):
    """Regression for #122740: a bridged default index must not make a valid lock look stale.

    The installer hands uv ``_base_environment()``. A pip mirror becomes
    ``UV_INDEX_URL``, and ``uv sync --locked`` / ``uv lock --check`` then
    re-resolve against that registry and reject a lock that still records
    the one it was built from. Verification drops the override.
    ``uv lock --check`` re-resolves, so the registry recorded in the lock
    (including a private or mirror-only one) is passed as ``--index``.
    ``uv sync --locked`` installs from the lock's absolute urls and does not
    get that flag. A resolving sync keeps the mirror.
    """
    monkeypatch.setenv("PIP_INDEX_URL", "https://mirror.example/simple")
    monkeypatch.setenv("UV_HTTP_TIMEOUT", "120")
    record = tmp_path / "calls.jsonl"
    uv = _recording_uv(tmp_path, record)
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "lock-index"\nversion = "0"\n', encoding="utf-8")
    lock = project / "uv.lock"
    # Same registry twice, plus a non-registry source: one --index, not three.
    private = "https://private.example/simple"
    lock.write_text(
        "version = 1\n"
        "[[package]]\nname = \"root\"\nsource = { virtual = \".\" }\n"
        "[[package]]\nname = \"demo\"\n"
        f"source = {{ registry = \"{private}\" }}\n"
        "[[package]]\nname = \"other\"\n"
        f"source = {{ registry = \"{private}\" }}\n",
        encoding="utf-8",
    )
    assert lockfile_registries(lock) == [private]
    assert _registries_in_lock_text(lock.read_text(encoding="utf-8")) == [private]
    assert lockfile_registries(project / "missing.lock") == []
    lock_bytes = lock.read_bytes()

    env = _base_environment()
    assert env["UV_INDEX_URL"] == "https://mirror.example/simple"
    # An explicit extra index does not replace the default, so it must survive
    # verification. UV_DEFAULT_INDEX does replace it and must not.
    env["UV_INDEX"] = "https://extra.example/simple"
    env["UV_DEFAULT_INDEX"] = "https://other-mirror.example/simple"
    environment = PythonEnvironment(
        uv=uv, python=tmp_path / "python", destination=tmp_path / "venv",
        cache=tmp_path / "cache", env=env,
    )
    environment.sync(project, locked=True, no_default_groups=True,
                     no_install_project=True, timeout=30)
    environment.check_lock(project)
    environment.sync(project, timeout=30)

    rows = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]
    locked = next(row for row in rows if "--locked" in row["args"])
    checked = next(row for row in rows if row["args"][:1] == ["lock"] and "--check" in row["args"]
                   and "--offline" not in row["args"])
    frozen = next(row for row in rows if "--frozen" in row["args"])
    for row in (locked, checked):
        assert row["UV_INDEX_URL"] is None
        assert row["UV_DEFAULT_INDEX"] is None
        assert row["UV_HTTP_TIMEOUT"] == "120"
        assert row["UV_INDEX"] == "https://extra.example/simple"
        assert "--no-config" not in row["args"]
    assert "--frozen" not in locked["args"]
    assert _index_args(locked["args"]) == []
    assert _index_args(checked["args"]) == [private]
    assert _index_args(frozen["args"]) == []
    assert frozen["UV_INDEX_URL"] == "https://mirror.example/simple"
    assert frozen["UV_DEFAULT_INDEX"] == "https://other-mirror.example/simple"
    assert frozen["UV_HTTP_TIMEOUT"] == "120"
    assert lock.read_bytes() == lock_bytes


def test_uv_own_download_timeout_names_the_concurrency_knob():
    # uv's real tail when its HTTP retries run out on a slow link (#148262).
    output = ("error: Failed to download `pydantic==2.14.1`\n"
              "  Caused by: Request failed after 5 retries in 127.8s\n"
              "  Caused by: operation timed out\n")
    assert "UV_CONCURRENT_DOWNLOADS" in classify_uv_failure("sync", 1, output).remedy
    local_write = "error: Failed to write to the cache\n  Caused by: operation timed out\n"
    assert "UV_CONCURRENT_DOWNLOADS" not in classify_uv_failure("sync", 1, local_write).remedy
