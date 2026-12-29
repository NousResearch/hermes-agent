"""A bundled Bash option that takes a value does not name a script to scan.

Regression for #178851: ``bash -neuo pipefail -c :`` is an inline shell
command. The ``pipefail`` token is the value of ``-o`` inside ``-neuo`` and
must not be treated as a script operand.
"""

from __future__ import annotations

from cron.lifecycle_guard import _iter_referenced_shell_scripts


def test_bundled_bash_o_value_is_not_a_referenced_script(tmp_path):
    assert list(_iter_referenced_shell_scripts("bash -neuo pipefail -c :", cwd=str(tmp_path))) == []


def test_standalone_bash_o_value_is_not_a_referenced_script(tmp_path):
    assert list(_iter_referenced_shell_scripts("bash -o pipefail -c :", cwd=str(tmp_path))) == []


def test_bundled_bash_o_value_does_not_hide_a_real_script(tmp_path):
    script = tmp_path / "task.sh"
    script.write_text("echo ok\n", encoding="utf-8")

    assert list(_iter_referenced_shell_scripts(f"bash -neuo pipefail {script}", cwd=str(tmp_path))) == [
        (script, True)
    ]
