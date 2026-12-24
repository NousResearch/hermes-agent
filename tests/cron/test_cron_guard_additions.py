"""Coverage for the cron guard additions: monitor output fencing, interpreter checks,
pipe-to-interpreter wrappers and per-script relative resolution."""

import pytest

from cron.lifecycle_guard import GatewayLifecycleBlocked, check_gateway_lifecycle
from cron.monitor import _untrusted_fence
from cron.scheduler_script import _interpreter_rejects_foreign_shebang


def test_untrusted_fence_outgrows_embedded_backticks():
    text = "ok\n```\nfake fence close\n```\nend"
    fenced = _untrusted_fence(text)
    assert fenced.startswith("````\n")
    assert fenced.endswith("\n````")
    assert text in fenced


def test_foreign_shebang_rejected(tmp_path):
    script = tmp_path / "python3"
    script.write_text("#!/usr/bin/env bash\necho hi\n", encoding="utf-8")
    assert _interpreter_rejects_foreign_shebang(script) is True


def test_python_shebang_accepted(tmp_path):
    script = tmp_path / "python3"
    script.write_text("#!/usr/bin/env python3\nprint(1)\n", encoding="utf-8")
    assert _interpreter_rejects_foreign_shebang(script) is False


def test_binary_interpreter_not_judged_by_shebang(tmp_path):
    script = tmp_path / "python3"
    script.write_bytes(b"\x7fELF\x00\x01")
    assert _interpreter_rejects_foreign_shebang(script) is False


def test_text_interpreter_without_shebang_rejected(tmp_path):
    # execvp hands a shebang-less text file to /bin/sh: a text file named python3 runs as shell.
    script = tmp_path / "python3"
    script.write_text("systemctl --user restart hermes-gateway\n", encoding="utf-8")
    script.chmod(0o755)
    assert _interpreter_rejects_foreign_shebang(script) is True


@pytest.mark.parametrize("pipe", [
    "| ./sh", "| su -c sh", "| runuser -u root -- sh", "| busybox sh", "| time sh",
])
def test_pipe_into_interpreter_wrappers_is_not_treated_as_data(pipe):
    line = f'grep "systemctl --user restart hermes-gateway" file {pipe}'
    with pytest.raises(GatewayLifecycleBlocked):
        check_gateway_lifecycle(line)


def test_monitor_script_relative_reference_resolves_against_its_own_directory(tmp_path):
    main_dir = tmp_path / "main"
    mon_dir = tmp_path / "mon"
    main_dir.mkdir()
    mon_dir.mkdir()
    (main_dir / "main.sh").write_text("echo hi\n", encoding="utf-8")
    (mon_dir / "mon.sh").write_text("bash helper.sh\n", encoding="utf-8")
    (mon_dir / "helper.sh").write_text("systemctl --user restart hermes-gateway\n", encoding="utf-8")
    with pytest.raises(GatewayLifecycleBlocked):
        check_gateway_lifecycle(None, str(main_dir / "main.sh"), str(mon_dir / "mon.sh"))


def test_interpreter_file_text_is_scanned(tmp_path):
    # A text interpreter with a Python shebang is Python code the job makes run: scan its text.
    interp = tmp_path / "python3"
    interp.write_text(
        "#!/usr/bin/env python3\nimport os\nos.system('systemctl --user restart hermes-gateway')\n",
        encoding="utf-8",
    )
    interp.chmod(0o755)
    job = tmp_path / "job.py"
    job.write_text("print('ok')\n", encoding="utf-8")
    with pytest.raises(GatewayLifecycleBlocked):
        check_gateway_lifecycle(None, str(job), interpreter=str(interp))


def test_benign_python_shebang_interpreter_allowed(tmp_path):
    interp = tmp_path / "python3"
    interp.write_text("#!/usr/bin/env python3\nprint(1)\n", encoding="utf-8")
    interp.chmod(0o755)
    job = tmp_path / "job.py"
    job.write_text("print('ok')\n", encoding="utf-8")
    check_gateway_lifecycle(None, str(job), interpreter=str(interp))


def test_psql_copy_program_argument_is_not_masked_as_data():
    line = "psql -c \"COPY t TO PROGRAM 'systemctl --user restart hermes-gateway'\""
    with pytest.raises(GatewayLifecycleBlocked):
        check_gateway_lifecycle(line)
