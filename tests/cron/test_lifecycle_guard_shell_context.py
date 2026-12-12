"""Shell quote state belongs to one command context, not the entire input."""

import pytest

from cron.lifecycle_guard import scan_gateway_lifecycle


@pytest.mark.parametrize("substitution", ["$(\n./helper.sh\n)", "`\n./helper.sh\n`"])
def test_double_quoted_substitution_walks_scripts_but_literal_text_does_not(tmp_path, substitution):
    (tmp_path / "helper.sh").write_text("hermes gateway restart\n", encoding="utf-8")
    cwd = str(tmp_path)
    assert scan_gateway_lifecycle(f"printf '%s' '{substitution}'", cwd=cwd) == (False, None)
    assert scan_gateway_lifecycle(f'printf \'%s\' "{substitution}"', cwd=cwd) == (True, None)


@pytest.mark.parametrize("prefix", ["printf ok # don't join lines\n", "cat <<EOF\n'\nEOF\n", "printf $'it\\'s'\n"])
def test_apostrophe_does_not_consume_the_next_command(tmp_path, prefix):
    script = tmp_path / "helper.sh"
    command = prefix + "./helper.sh\n# '"  # Pairs with the earlier apostrophe only in a flat scan.
    script.write_text("echo ok\n", encoding="utf-8")
    assert scan_gateway_lifecycle(command, cwd=str(tmp_path)) == (False, None)
    script.write_text("hermes gateway restart\n", encoding="utf-8")
    assert scan_gateway_lifecycle(command, cwd=str(tmp_path)) == (True, None)
