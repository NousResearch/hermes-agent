"""uv run passes a quoted heredoc to its interpreter; it is not a shell script (#127995)."""

import pytest

from approval.detection.shell_heredoc import strip_inert_heredoc_bodies
from cron.lifecycle_guard import contains_gateway_lifecycle_command_or_referenced_script as guard


@pytest.mark.parametrize('prefix', [
    'python3 -',
    'uv run python -',
    'uv run --with pandas python3 -',
    'uv run --python 3.11 --no-project python -',
    'uv run --with=pandas --python=3.11 --offline --frozen python -',
    'uv run --with-requirements requirements.txt --with-editable ./pkg python -',
    'uv run -p 3.11 -q --isolated --no-sync python -',
    '/usr/local/bin/uv run /usr/bin/python3 -',
    'MODE=test env timeout 60 uv run python -',
    'timeout 60 uv run python -',
])
def test_uv_python_data_path_is_not_walked_as_an_executed_script(tmp_path, prefix):
    data = tmp_path / 'data.bin'
    data.write_bytes(b'\0' * (2 * 1024 * 1024))
    command = f"{prefix} <<'PY'\nfrom pathlib import Path\nprint(Path('{data}').stat().st_size)\nPY"
    assert guard(command, cwd=str(tmp_path)) is False


@pytest.mark.parametrize(('prefix', 'delimiter', 'body'), [
    ('uv run python -', "'PY'", "import os\nos.system('hermes gateway restart')"),
    ('uv run --with pandas python -', "'PY'", 'bash {script}'),
    ('uv run bash', "'PY'", 'bash {script}'),
    ('uv run sh', "'PY'", 'bash {script}'),
    ('uv run python -', 'PY', '$(hermes gateway restart)'),
    ('uv run --unknown python -', "'PY'", 'bash {script}'),
    ('uv run python -', "'PY' | sh", 'bash {script}'),
])
def test_uv_does_not_hide_lifecycle_code_or_shell_consumers(tmp_path, prefix, delimiter, body):
    script = tmp_path / 'restart.sh'
    script.write_text('hermes gateway restart\n', encoding='utf-8')
    command = f"{prefix} <<{delimiter}\n{body.format(script=script)}\nPY"
    assert strip_inert_heredoc_bodies(command, mask_code_consumers=False) == command
    assert guard(command, cwd=str(tmp_path)) is True
