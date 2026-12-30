"""A managed llama-server child never inherits credential-shaped environment variables.

Issue #116109: on Windows the bundled libomp.dll crashed with STATUS_HEAP_CORRUPTION during
initialisation whenever one `*_API_KEY` variable was present in the inherited Desktop environment
and loaded fine with only that variable removed. Credentials have no business in a native
inference child regardless of the crash, so the supervisor scrubs them at its spawn. The scrub
is the supervisor's, not spawn_server's: the same spawner backs bounded_probe_run (git,
PowerShell, update probes) whose children legitimately need GH_TOKEN / HF_TOKEN.
"""

import os
import subprocess
from types import SimpleNamespace

from hermes_cli.local_runtime import supervisor
from hermes_cli.local_runtime.processes import server_child_env, spawn_server
from hermes_constants import get_hermes_home


def _spawned_llama_server_env(tmp_path, monkeypatch):
    """The ``env=`` the supervisor hands its llama-server spawn."""
    monkeypatch.setattr(supervisor, "runtimes_root", lambda: tmp_path / "runtime")
    monkeypatch.setattr(supervisor, "_direct_io_args", lambda exe: [])
    spawns = []
    monkeypatch.setattr(supervisor, "spawn_server", lambda argv, **kwargs: (
        spawns.append(kwargs) or SimpleNamespace(pid=123, poll=lambda: 0), None,
    ))
    sup = supervisor.LlamaServerSupervisor(tmp_path / "engine" / "llama-server", tmp_path / "models", port=19002)
    monkeypatch.setattr(sup, "_write_state", lambda: None)
    try:
        sup._spawn()
    finally:
        sup.stop()
    return spawns[0]["env"]


def test_supervisor_spawns_llama_server_without_credentials_but_keeps_runtime_env(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-secret")
    monkeypatch.setenv("SOME_TOKEN", "t")
    monkeypatch.setenv("DB_PASSWORD", "p")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    child_env = _spawned_llama_server_env(tmp_path, monkeypatch)
    assert "FIRECRAWL_API_KEY" not in child_env
    assert "SOME_TOKEN" not in child_env
    assert "DB_PASSWORD" not in child_env
    assert child_env["CUDA_VISIBLE_DEVICES"] == "0"
    assert child_env["OMP_NUM_THREADS"] == "4"
    assert child_env["PATH"] == os.environ["PATH"]


def test_supervisor_withholds_credentials_whose_names_do_not_look_like_one(tmp_path, monkeypatch):
    """A provider key without an ``_API_KEY`` suffix, a cloud access key id and the name config.yaml
    points a provider at are credentials Hermes reads; names that only resemble them are not."""
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("providers:\n  corp:\n    key_env: CORP_GATEWAY_KEY\n", encoding="utf-8")
    withheld = ["AZURE_ANTHROPIC_KEY", "AWS_ACCESS_KEY_ID", "CORP_GATEWAY_KEY"]
    kept = ["CORP_GATEWAY_URL", "MY_TOOL_KEY", "MY_TOOL_SETTING", "HSA_OVERRIDE_GFX_VERSION"]
    for name in withheld + kept:
        monkeypatch.setenv(name, "value-" + name)
    child_env = _spawned_llama_server_env(tmp_path, monkeypatch)
    assert {name: child_env.get(name) for name in withheld + kept} == {
        **dict.fromkeys(withheld), **{name: "value-" + name for name in kept}}
    assert child_env["PATH"] == os.environ["PATH"]


def test_spawn_server_keeps_the_callers_environment(monkeypatch):
    """The generic spawner (bounded_probe_run's git/PowerShell probes) must pass an explicit
    ``env=`` through untouched: a gh-backed credential helper needs GITHUB_TOKEN."""
    # A stub Popen has no native process handle for Windows job assignment or resume.
    if os.name == "nt":
        from unittest.mock import Mock
        from hermes_cli.local_runtime import processes
        monkeypatch.setattr(processes, "_WindowsJob", Mock())
        monkeypatch.setattr(processes, "psutil", Mock())
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kwargs: SimpleNamespace(pid=123, kwargs=kwargs))
    proc, _job = spawn_server(["git", "fetch"], env={"GITHUB_TOKEN": "g", "PATH": "/bin"})
    assert proc.kwargs["env"] == {"GITHUB_TOKEN": "g", "PATH": "/bin"}


def test_server_child_env_is_case_insensitive_and_pure():
    base = {"openai_api_key": "k", "Path": "C:\\x", "GITHUB_TOKEN": "g", "HSA_OVERRIDE_GFX_VERSION": "11"}
    assert server_child_env(base) == {"Path": "C:\\x", "HSA_OVERRIDE_GFX_VERSION": "11"}
    assert base["openai_api_key"] == "k"  # input untouched
