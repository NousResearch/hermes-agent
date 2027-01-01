"""Ad-hoc verification script cleanup when the temp dir is an alias (macOS ``/tmp`` -> ``/private/tmp``)."""

import os
from unittest.mock import patch

import pytest

from approval.gate import detect_dangerous_command


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("command, dangerous", [
    ("rm -f /tmp/hermes-verify-example.py", False),
    ("rm -f /tmp/hermes-ad-hoc-example.py", False),
    ("rm -f /tmp/other.py", True),
    ("rm -f /tmp/nested/hermes-verify-example.py", True),
    ("rm -rf /tmp/hermes-verify-example.py", True),
])
def test_root_level_temp_alias_exempts_only_the_script_itself(tmp_path, command, dangerous):
    real_temp = tmp_path / "private_tmp"
    real_temp.mkdir()
    realpath = os.path.realpath

    def alias_realpath(path, **kwargs):
        text = str(path)
        if text == "/tmp" or text.startswith("/tmp/"):
            return str(real_temp) + text[len("/tmp"):]
        return realpath(text, **kwargs)

    with patch("tempfile.gettempdir", return_value="/tmp"), patch("os.path.realpath", side_effect=alias_realpath):
        assert detect_dangerous_command(command)[0] is dangerous
