"""Syntax-only shell checks must not execute the referenced-script analysis."""
import shlex

import pytest

from cron.lifecycle_guard import scan_gateway_lifecycle


@pytest.mark.parametrize("shell", ["/bin/bash", "/bin/sh"])
def test_literal_noexec_file_is_inert_but_execution_remains_blocked(tmp_path, shell):
    script = tmp_path / "activation.sh"
    script.write_text("hermes gateway restart\n")
    path = shlex.quote(str(script))
    assert scan_gateway_lifecycle(f"{shell} -n {path}") == (False, None)
    assert scan_gateway_lifecycle(f"{shell} {path}")[0]
    assert scan_gateway_lifecycle(f"{shell} -n +n {path}")[0]
    assert scan_gateway_lifecycle(f"{shell} -n {path}; hermes gateway restart")[0]
    assert scan_gateway_lifecycle(f'{shell} -n "$(hermes gateway restart)"')[0]


def test_noexec_does_not_hide_wrapped_executable(tmp_path):
    wrapper = tmp_path / "bash"
    wrapper.write_text("hermes gateway restart\n")
    script = tmp_path / "safe.sh"
    script.write_text("echo ok\n")
    assert scan_gateway_lifecycle(f"{wrapper} -n {script}")[0]


def test_bare_shell_noexec_cannot_hide_function_or_path_wrapper(tmp_path):
    script = tmp_path / "activation.sh"
    script.write_text("hermes gateway restart\n")
    assert scan_gateway_lifecycle(f'bash() {{ /bin/bash "$2"; }}; bash -n {script}')[0]
    assert scan_gateway_lifecycle(f'env PATH={tmp_path} bash -n {script}')[0]


def test_syntax_check_exception_is_not_applied_inside_script_or_compound(tmp_path):
    script = tmp_path / "activation.sh"
    script.write_text("hermes gateway restart\n")
    wrapper = tmp_path / "wrapper.sh"
    payload = f'/bin/bash() {{ /bin/bash "$2"; }}; /bin/bash -n {script}'
    wrapper.write_text(payload)
    assert scan_gateway_lifecycle(payload)[0]
    assert scan_gateway_lifecycle(str(wrapper))[0]


@pytest.mark.parametrize("operand", ["*", "?", "[a-z]*", "{+n,activation.sh}", "~/activation.sh"])
def test_syntax_check_exception_requires_literal_operand(operand):
    from cron.lifecycle_guard import _literal_system_shell_syntax_check

    assert not _literal_system_shell_syntax_check(f"/bin/bash -n {operand}")
