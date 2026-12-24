"""Coverage for the cron guard additions: monitor output fencing and foreign-shebang interpreters."""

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
