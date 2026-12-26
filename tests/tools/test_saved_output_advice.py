"""The notice on a saved execute_code output must lead to all of it, not only what read_file shows."""

import json
import re

import pytest

from tools.code_execution_tool import _truncate_stdout_text, execute_code
from tools.code_kernel import shutdown_all_kernels


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("text", ["世界😀 abc" * 9000 + "\nlast", "x" * 1_050_000], ids=["cjk", "runner-spill"])
def test_long_line_advice_reads_everything(text, tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    source = tmp_path / "in.txt"
    source.write_text(text, encoding="utf-8")
    try:
        first = json.loads(execute_code(f"print(open({str(source)!r}, encoding='utf-8').read(), end='')", task_id="adv"))
        match = re.search(r"use execute_code: (.+) and advance the range", first["warning"])
        assert match, first["warning"]
        got = ""
        for at in range(0, len(text), 12000):
            part = json.loads(execute_code(match.group(1).replace("[0:12000]", f"[{at}:{at + 12000}]"), task_id="adv"))
            assert not part["stdout_truncated"]
            got += part["output"].removesuffix("\n")
        assert got == text
    finally:
        shutdown_all_kernels()


def test_advice_is_unchanged_when_read_file_shows_every_line():
    _, meta = _truncate_stdout_text(("x" * 2000 + "\n") * 40)
    path = meta["stdout_spill_path"]
    assert meta["warning"].endswith(f'page it with read_file(path="{path}", offset=...) instead of re-running.')


def test_short_output_has_no_notice():
    assert "warning" not in _truncate_stdout_text("x" * 3000)[1]
