"""PM runtime dependencies survive the kernel child boundary (#124049)."""

import json
import os
import sys
import venv
import zipfile
from pathlib import Path

import pytest

from pm.environments import install_state_dir, runtime_facts_path, site_packages, venv_python
from tools import code_execution_env, code_execution_tool
from tools.code_kernel import shutdown_all_kernels


@pytest.fixture
def runtime_dependency(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "h"))
    root = Path(code_execution_env.__file__).resolve().parents[1]
    generation = install_state_dir(root) / "environments" / "fixture" / "venv"
    generation.mkdir(parents=True)
    (generation / "pyvenv.cfg").write_text(
        f"version = {sys.version_info.major}.{sys.version_info.minor}.0\n", encoding="utf-8"
    )
    packages = site_packages(generation)
    packages.mkdir(parents=True)
    (packages / "pm_fixture_dependency.py").write_text("VALUE = 'runtime-dependency'\n", encoding="utf-8")
    facts = runtime_facts_path(root)
    facts.write_text(json.dumps({"packages": {"venv": {"environment": str(generation)}}}), encoding="utf-8")
    user_lib = tmp_path / "user-lib"
    user_lib.mkdir()
    (user_lib / "user_fixture_dependency.py").write_text("VALUE = 'user-dependency'\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, packages, user_lib))))
    monkeypatch.syspath_prepend(str(packages))  # activation puts it on both
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    shutdown_all_kernels()
    yield packages
    shutdown_all_kernels()


def _select_newer_generation(running_packages):
    """PM selected a generation this process hasn't adopted: it keeps running on the older one."""
    running = next(p for p in running_packages.parents if p.name == "venv")
    newer = running.parents[1] / "newer" / "venv"
    site_packages(newer).mkdir(parents=True)
    (newer / "pyvenv.cfg").write_text((running / "pyvenv.cfg").read_text(encoding="utf-8"), encoding="utf-8")
    runtime_facts_path(Path(code_execution_env.__file__).resolve().parents[1]).write_text(
        json.dumps({"packages": {"venv": {"environment": str(newer)}}}), encoding="utf-8")


@pytest.mark.parametrize("mode", ["strict", "project"])
def test_runtime_dependencies_import_in_persistent_kernel(runtime_dependency, monkeypatch, mode):
    monkeypatch.setattr(code_execution_tool, "_load_config", lambda: {"mode": mode, "timeout": 15})
    first = json.loads(code_execution_tool.execute_code(
        "import pm_fixture_dependency as dep\nimport user_fixture_dependency as user\nprint(dep.VALUE, user.VALUE)",
        task_id="pm-runtime-import",
    ))
    assert first["status"] == "success", first
    assert "runtime-dependency user-dependency" in first["output"]
    second = json.loads(code_execution_tool.execute_code("print(dep.VALUE)", task_id="pm-runtime-import"))
    assert second["status"] == "success", second
    assert second["kernel"]["reused"] is True
    assert "runtime-dependency" in second["output"]


@pytest.mark.parametrize("state", ["selected", "newer_selected", pytest.param(
    "newer_selected_linked_home", marks=pytest.mark.platforms("posix"))])
def test_project_interpreter_keeps_runtime_dependencies_out(runtime_dependency, tmp_path, monkeypatch, state):
    if state != "selected":
        _select_newer_generation(runtime_dependency)
    if state == "newer_selected_linked_home":  # activation wrote the resolved path
        (tmp_path / "link").symlink_to(tmp_path / "h", target_is_directory=True)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "link"))
    project = tmp_path / "project-env"
    venv.EnvBuilder(with_pip=False).create(project)
    monkeypatch.setenv("VIRTUAL_ENV", str(project))
    monkeypatch.setattr(code_execution_tool, "_load_config", lambda: {"mode": "project", "timeout": 15})
    assert code_execution_env._resolve_child_python("project") == str(venv_python(project))
    result = json.loads(code_execution_tool.execute_code(
        "import importlib.util\nimport user_fixture_dependency as user\n"
        "print(importlib.util.find_spec('pm_fixture_dependency') is None, user.VALUE)",
        task_id="pm-project-isolation",
    ))
    assert result["status"] == "success", result
    assert "True user-dependency" in result["output"]


def test_a_venv_interpreter_does_not_get_its_own_packages_again(runtime_dependency, monkeypatch):
    """Started from the older environment's own Python (a checkout's ``.venv``), the kernel has them already."""
    from terminal_backends import local

    _select_newer_generation(runtime_dependency)
    monkeypatch.setattr(sys, "prefix", str(next(p for p in runtime_dependency.parents if p.name == "venv")))
    monkeypatch.setattr(local, "_hermes_site_packages", [runtime_dependency])
    env = code_execution_env._build_child_env(
        rpc_endpoint="", rpc_token="", tmpdir="staging", child_python=sys.executable)
    assert str(runtime_dependency) not in env["PYTHONPATH"].split(os.pathsep)


@pytest.mark.parametrize("newer_selected", [False, True])
def test_packed_dependency_imports_in_kernel(runtime_dependency, monkeypatch, newer_selected):
    """Bundles pack SDKs into archives listed in a .pth file, which PYTHONPATH doesn't process."""
    if newer_selected:
        _select_newer_generation(runtime_dependency)
    with zipfile.ZipFile(runtime_dependency / "packed_fixture.hpkg", "w") as archive:
        archive.writestr("packed_fixture/__init__.py", "VALUE = 'packed-dependency'\n")
    (runtime_dependency / "_hermes_hpkg.pth").write_text("packed_fixture.hpkg\n", encoding="utf-8")
    monkeypatch.setattr(code_execution_tool, "_load_config", lambda: {"mode": "strict", "timeout": 15})
    result = json.loads(code_execution_tool.execute_code(
        "import packed_fixture\nprint(packed_fixture.VALUE)", task_id="pm-packed-import"))
    assert result["status"] == "success", result
    assert "packed-dependency" in result["output"]


@pytest.mark.parametrize("newer_selected", [False, True])
@pytest.mark.parametrize("mode", ["strict", "project"])
def test_processes_a_cell_starts_do_not_inherit_the_runtime_packages(
        runtime_dependency, tmp_path, monkeypatch, mode, newer_selected):
    """Another environment's pip would uninstall from that directory (#155952). The user's own entries stay, the
    empty one (the current directory) included, and a relative one still follows a terminal ``cd``."""
    from tools.terminal_tool import clear_session_cwd, record_session_cwd

    if newer_selected:
        _select_newer_generation(runtime_dependency)
    user_lib = str(tmp_path / "user-lib")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(runtime_dependency), "", "lib", user_lib]))
    monkeypatch.setattr(code_execution_tool, "_load_config", lambda: {"mode": mode, "timeout": 15})
    for name in ("one", "two"):
        (tmp_path / name / "lib").mkdir(parents=True)
        (tmp_path / name / "lib" / "where.py").write_text(f"VALUE = {name!r}\n", encoding="utf-8")

    def run(code):
        result = json.loads(code_execution_tool.execute_code(code, task_id="pm-child-path"))
        assert result["status"] == "success", result
        return result["output"]

    try:
        record_session_cwd("pm-child-path", str(tmp_path / "one"))
        child = json.loads(run(
            "import json, os, subprocess, sys\nimport pm_fixture_dependency\n"
            "print(subprocess.run([sys.executable, '-c', 'import json, os; print(json.dumps(dict(os.environ)))'],"
            " capture_output=True, text=True, check=True).stdout)"))
        entries = child["PYTHONPATH"].split(os.pathsep)
        assert str(runtime_dependency) not in entries
        assert entries[-3:] == ["", "lib", user_lib]
        assert not any(str(runtime_dependency) in value for value in child.values())
        if mode == "project":
            record_session_cwd("pm-child-path", str(tmp_path / "two"))
            assert "two runtime-dependency" in run(
                "import where\nprint(where.VALUE, __import__('pm_fixture_dependency').VALUE)")
    finally:
        shutdown_all_kernels()
        clear_session_cwd("pm-child-path")
