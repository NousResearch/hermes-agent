"""Consent binds the script an interpreter runs, not the interpreter: ``sh build`` is identified by
``build``. Real subprocesses against temp lanes; the allowlist lives in the test's isolated HERMES_HOME.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent import project_setup, shell_hooks


@pytest.fixture(autouse=True)
def _reset():
    shell_hooks.reset_for_tests()
    yield
    shell_hooks.reset_for_tests()


def _lane(tmp_path: Path, name: str, build_body: str) -> Path:
    root = tmp_path / name
    (root / ".git").mkdir(parents=True)
    (root / "build").write_text(build_body + "\n")  # extensionless, not executable: run via ``sh build``
    return root


@pytest.mark.platforms("posix")
def test_approved_extensionless_interpreter_script_does_not_cover_a_different_one(tmp_path):
    approved = _lane(tmp_path, "approved", "echo approved > marker")
    fresh = _lane(tmp_path, "fresh", "echo other > marker")
    tasks = project_setup.configured_tasks({"hooks": {"project_setup": [{"command": "sh build"}]}})
    run = lambda root, accept: project_setup.run_setup(tasks, root=str(root), phase="init", accept=accept,
                                                       interactive=False)

    assert run(approved, True)["status"] == "ready"
    assert (approved / "marker").read_text().strip() == "approved"
    assert run(approved, False)["status"] == "ready"  # unchanged script keeps its consent

    other = run(fresh, False)
    assert other["status"] == "needs_consent" and other["tasks"][0]["status"] == "changed"
    assert not (fresh / "marker").exists()


@pytest.mark.parametrize("command, operand, verifiable", [
    ("sh build", "build", True),
    ("bash -e -o pipefail build --fast", "build", True),
    ("/usr/bin/env FOO=1 python3 -u build", "build", True),
    ("node --require ./hook.js build", "build", True),
    ("php -f build", "build", True),
    ("sh missing", "missing", False),          # named script cannot be hashed: consent binds nothing
    ("env -S 'sh build'", None, False),        # env rewrites the command line
    ("sh -ec 'echo hi'", None, True),          # inline code: the command text is the identity
    ("python -m pip install -e .", None, True),
    ("npm ci", None, True),                    # not an interpreter invocation: unchanged behaviour
])
def test_interpreter_operand_is_the_identity(tmp_path, command, operand, verifiable):
    (tmp_path / "build").write_text("true\n")
    resolved, _ = shell_hooks._interpreter_operand(shell_hooks.split_command_line(command))
    assert resolved == operand
    assert shell_hooks.script_identity_verifiable(command, cwd=str(tmp_path)) is verifiable
    if operand == "build":
        assert shell_hooks.script_sha256(command, cwd=str(tmp_path)) is not None
