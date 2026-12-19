"""Paths inside a non-shell interpreter script are mentions, not executions.

The referenced-script walk reads an executed script's text and tokenizes it as shell. For a
``#!/usr/bin/env python3`` script that text is Python: ``os.path.expanduser("~/.hermes/state.db")``
splits at the parenthesis and leaves the quoted path in command position, so the walk took a
data file the script merely names for a script it executes, and failed the whole command closed
when that file could not be read (a live SQLite database, an oversized file). The walk's own
contract is that a mere data mention must never trip a fail-closed verdict.

Mentions are still read and scanned, so an interpreter script that hands a restart command or a
restart script to ``os.system``/``subprocess`` is still blocked.
"""

from __future__ import annotations

import os

from cron.lifecycle_guard import (
    _MAX_LIFECYCLE_SCAN_LINE_BYTES,
    _MAX_REFERENCED_SCRIPT_BYTES,
    scan_gateway_lifecycle,
)
from hermes_cli.sqlite_safe_read import connect_tracked


def _script(path, body, shebang="#!/usr/bin/env python3"):
    path.write_text((shebang + "\n" if shebang else "") + body, encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def _oversized(path):
    path.write_bytes(b"x" * (_MAX_REFERENCED_SCRIPT_BYTES + 1))
    return path


def test_python_script_naming_a_live_sqlite_db_is_allowed(tmp_path):
    db = tmp_path / "state.db"
    conn = connect_tracked(db)
    try:
        script = _script(tmp_path / "report.py", f'import os\nDB = os.path.expanduser("{db}")\n')
        assert scan_gateway_lifecycle(f"{script} --send") == (False, None)
    finally:
        conn.close()


def test_python_script_naming_an_oversized_file_is_allowed(tmp_path):
    data = _oversized(tmp_path / "history.jsonl")
    script = _script(tmp_path / "report.py", f'open("{data}").read()\n')
    assert scan_gateway_lifecycle(str(script)) == (False, None)


def test_env_dash_s_python_shebang_counts_as_an_interpreter(tmp_path):
    data = _oversized(tmp_path / "history.jsonl")
    script = _script(tmp_path / "report.py", f'open("{data}").read()\n',
                     shebang="#!/usr/bin/env -S python3 -u")
    assert scan_gateway_lifecycle(str(script)) == (False, None)


def test_python_script_that_restarts_the_gateway_is_still_blocked(tmp_path):
    script = _script(tmp_path / "bounce.py",
                     'import os\nos.system("systemctl --user restart hermes-gateway")\n')
    assert scan_gateway_lifecycle(str(script))[0] is True


def test_python_script_handing_off_to_a_restart_script_is_still_blocked(tmp_path):
    restart = _script(tmp_path / "restart.sh", "hermes gateway restart\n", shebang="#!/bin/sh")
    script = _script(tmp_path / "bounce.py",
                     f'import os\nos.system("{restart}")\n')
    assert scan_gateway_lifecycle(str(script))[0] is True


def test_shell_script_executing_an_oversized_file_still_fails_closed(tmp_path):
    big = _oversized(tmp_path / "big.sh")
    script = _script(tmp_path / "run.sh", f"{big}\n", shebang="#!/usr/bin/env bash")
    unsafe, refusal = scan_gateway_lifecycle(str(script))
    assert unsafe is True and refusal


def test_bundled_node_cli_importing_an_oversized_chunk_is_allowed(tmp_path):
    # npm's node_modules/.bin/<cli> symlink to an ESM entry that imports a >1 MiB bundled chunk:
    # `import("./dist/chunk.js")` tokenizes as a command word. A readable chunk is still scanned.
    pkg = tmp_path / "node_modules" / "cli"
    (pkg / "dist").mkdir(parents=True)
    _oversized(pkg / "dist" / "chunk.js")
    (pkg / "dist" / "small.js").write_text("export const x = 1;\n", encoding="utf-8")
    entry = _script(pkg / "cli.mjs", 'await import("./dist/chunk.js");\nawait import("./dist/small.js");\n',
                    shebang="#!/usr/bin/env node")
    (tmp_path / "node_modules" / ".bin").mkdir()
    (tmp_path / "node_modules" / ".bin" / "cli").symlink_to(entry)
    assert scan_gateway_lifecycle("node_modules/.bin/cli --help", cwd=str(tmp_path)) == (False, None)

    (pkg / "dist" / "small.js").write_text('run("hermes gateway restart");\n', encoding="utf-8")
    assert scan_gateway_lifecycle("node_modules/.bin/cli --help", cwd=str(tmp_path))[0] is True


def test_a_mention_never_stands_in_for_a_later_shell_execution(tmp_path):
    # Mentioned first by an interpreter script, then run for real: the run is still checked. And a
    # shell launcher ignores the shebang, so a python-shebang file run by bash is shell text.
    _oversized(tmp_path / "big.sh")
    _script(tmp_path / "report.py", 'open("./big.sh").read()\n')
    _script(tmp_path / "wrapper", "./big.sh\n")
    for command in ("./report.py; bash ./big.sh", "./report.py && ./big.sh", "bash ./wrapper", ". ./wrapper"):
        unsafe, refusal = scan_gateway_lifecycle(command, cwd=str(tmp_path))
        assert unsafe is True and refusal, command
    assert scan_gateway_lifecycle("./report.py; ./wrapper", cwd=str(tmp_path)) == (False, None)

    # Under the size cap but over the per-line cap: the mention's scan rejects it, and the later
    # run must not tokenize it through a free re-scan of the text the mention read.
    (tmp_path / "long.sh").write_text("x" * (_MAX_LIFECYCLE_SCAN_LINE_BYTES + 1) + "\n", encoding="utf-8")
    _script(tmp_path / "notes.py", 'open("./long.sh").read()\n')
    unsafe, refusal = scan_gateway_lifecycle("./notes.py; bash ./long.sh", cwd=str(tmp_path))
    assert unsafe is True and refusal

    # A healthy script that passed its own scan is re-checked for free: its first scan's line
    # spend must not refuse the later run.
    (tmp_path / "many.sh").write_text("# note\n" * 10_000 + "echo ok\n", encoding="utf-8")
    _script(tmp_path / "notes2.py", 'open("./many.sh").read()\n')
    assert scan_gateway_lifecycle("./notes2.py; bash ./many.sh", cwd=str(tmp_path)) == (False, None)


def test_shell_code_reached_from_interpreter_code_keeps_run_checks(tmp_path):
    # A readable shell helper an interpreter script hands to os.system() is checked as a run (the
    # gateway PID check included), and a heredoc body a python mention sees first is still scanned
    # as a run by the later explicit `bash`.
    pid = 424242
    _script(tmp_path / "helper.sh", f"kill {pid}\n", shebang="#!/bin/sh")
    _script(tmp_path / "run.py", f'import os\nos.system("{tmp_path}/helper.sh")\n')
    assert scan_gateway_lifecycle("./run.py", cwd=str(tmp_path), gateway_pid=pid)[0] is True

    _oversized(tmp_path / "oversize")
    _script(tmp_path / "notes.py", 'open("./generated.sh")\n')
    for body in (f"kill {pid}", "./oversize"):
        command = f"cat > generated.sh <<'EOF'\n{body}\nEOF\n./notes.py; bash ./generated.sh"
        assert scan_gateway_lifecycle(command, cwd=str(tmp_path), gateway_pid=pid)[0] is True, body

    # A later overwrite decides too: a python-shebang version first, then a shell version.
    _script(tmp_path / "hand.py", 'import os\nos.system("./gen")\n')
    command = (f"cat > gen <<'EOF'\n#!/usr/bin/env python3\nEOF\ncat > gen <<'EOF'\nkill {pid}\nEOF\n"
               "chmod +x gen; ./hand.py")
    assert scan_gateway_lifecycle(command, cwd=str(tmp_path), gateway_pid=pid)[0] is True


def test_data_files_interpreter_code_reads_are_not_run_as_shell(tmp_path):
    # A file list python reads is data: an oversized path listed in it is nothing to scan. An
    # executable shell helper without a shebang that the script hands off to is still a run.
    _oversized(tmp_path / "large.jsonl")
    (tmp_path / "files.txt").write_text("./large.jsonl\n", encoding="utf-8")
    _script(tmp_path / "report.py", 'open("./files.txt").read()\n')
    assert scan_gateway_lifecycle("./report.py", cwd=str(tmp_path)) == (False, None)

    _script(tmp_path / "helper", "./large.jsonl\n", shebang=None)
    _script(tmp_path / "run.py", 'import os\nos.system("./helper")\n')
    unsafe, refusal = scan_gateway_lifecycle("./run.py", cwd=str(tmp_path))
    assert unsafe is True and refusal


def test_unknown_or_env_wrapped_shell_shebangs_stay_shell(tmp_path):
    big = _oversized(tmp_path / "big.sh")
    for shebang in (
        "#!/usr/bin/env -u NODE bash", "#!/opt/tool/runner", "#!/usr/bin/env -S",
        # option clusters and options we cannot read exactly keep main's shell reading
        "#!/usr/bin/env -S -iu node bash", "#!/usr/bin/env -S -iC python bash", "#!/usr/bin/env -S --argv0 node bash",
    ):
        script = _script(tmp_path / "run", f"{big}\n", shebang=shebang)
        unsafe, refusal = scan_gateway_lifecycle(str(script))
        assert unsafe is True and refusal, shebang


def test_script_without_a_shebang_is_still_read_as_shell(tmp_path):
    # execve() hands a shebang-less script to /bin/sh (ENOEXEC), so it stays shell.
    big = _oversized(tmp_path / "big.sh")
    script = _script(tmp_path / "run", f"{big}\n", shebang=None)
    unsafe, refusal = scan_gateway_lifecycle(str(script))
    assert unsafe is True and refusal
