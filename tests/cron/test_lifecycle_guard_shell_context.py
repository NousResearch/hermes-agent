"""Shell quote state belongs to one command context, not the entire input."""

import pytest

from cron.lifecycle_guard import (
    GatewayLifecycleBlocked,
    _MAX_REFERENCED_SCRIPT_BYTES,
    check_gateway_lifecycle,
    scan_gateway_lifecycle,
)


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


def test_one_line_ansi_c_quote_ends_before_the_next_command(tmp_path):
    (tmp_path / "helper.sh").write_text("hermes gateway restart\n", encoding="utf-8")
    assert scan_gateway_lifecycle(r"printf $'it\'s' && ./helper.sh", cwd=str(tmp_path)) == (True, None)


def test_prompt_backticks_are_markdown_but_job_script_substitutions_still_run(tmp_path):
    runbook = tmp_path / "runbook.md"
    runbook.write_text("hermes gateway restart\n", encoding="utf-8")
    prompt = f"Follow the checklist in `{runbook}`"
    check_gateway_lifecycle(prompt)
    job = tmp_path / "job.sh"
    job.write_text('out="$(./helper.sh)"\n', encoding="utf-8")
    helper = tmp_path / "helper.sh"
    helper.write_text("echo ok\n", encoding="utf-8")
    check_gateway_lifecycle(prompt, str(job))
    helper.write_text("hermes gateway restart\n", encoding="utf-8")
    with pytest.raises(GatewayLifecycleBlocked, match="contains a gateway lifecycle command"):
        check_gateway_lifecycle(prompt, str(job))


@pytest.mark.parametrize(("name", "source"), [
    ("report.py", '#!/usr/bin/env python3\n"""Read `./data.csv`"""\n'),
    ("build.mjs", "#!/usr/bin/env node\nconst path = `./data.csv`;\n"),
])
def test_interpreter_backticks_do_not_execute_a_data_file(tmp_path, name, source):
    (tmp_path / "data.csv").write_bytes(b"x" * (_MAX_REFERENCED_SCRIPT_BYTES + 1))
    (tmp_path / name).write_text(source, encoding="utf-8")
    assert scan_gateway_lifecycle(f"./{name}", cwd=str(tmp_path)) == (False, None)
