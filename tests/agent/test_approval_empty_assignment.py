import os
import subprocess
import sys

import pytest

from agent.redact import redact_approval_display, redact_for_egress
from gateway.run import _redact_approval_command

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SECRET = "S3cretPassw0rd" + "9xQz"


def _card(command: str) -> str:
    return _redact_approval_command(redact_approval_display(command, is_command=True))


@pytest.mark.parametrize("command, shown", [
    ("API_KEY= rm -rf build", "API_KEY='' rm -rf build"),
    ("api_key= rm -rf build", "api_key='' rm -rf build"),
    ("API_KEY= ./scripts/release/deploy.sh --prod", "API_KEY='' ./scripts/release/deploy.sh --prod"),
    ("API_KEY= python3 wipe.py", "API_KEY='' python3 wipe.py"),
    ("API_KEY= g++ -o app main.cc", "API_KEY='' g++ -o app main.cc"),
    ("API_KEY= /usr/bin/x86_64-linux-gnu-g++-13 main.cc", "API_KEY='' /usr/bin/x86_64-linux-gnu-g++-13 main.cc"),
    ("API_KEY= clang++ main.cc", "API_KEY='' clang++ main.cc"),
    ("API_KEY= ./deploy*.sh --prod", "API_KEY='' ./deploy*.sh --prod"),
    ("API_KEY= ../bin/run?.sh", "API_KEY='' ../bin/run?.sh"),
    ("API_KEY= /opt/app/run?.sh", "API_KEY='' /opt/app/run?.sh"),
    ("API_KEY=\nrm -rf build", "API_KEY=''\nrm -rf build"),
    ("export API_KEY=\nrm -rf build", "export API_KEY=''\nrm -rf build"),
    ("API_KEY='' rm -rf build", "API_KEY='' rm -rf build"),
    ('API_KEY="" rm -rf build', 'API_KEY="" rm -rf build'),
    ("DB_PASSWORD= PGHOST=x rm -rf build", "DB_PASSWORD='' PGHOST=x rm -rf build"),
    ("API_KEY= DB_PASSWORD= rm -rf build", "API_KEY='' DB_PASSWORD='' rm -rf build"),
    ("cd app && API_KEY= rm -rf build", "cd app && API_KEY='' rm -rf build"),
    ("echo 'a; b' | API_KEY= sh -s", "echo 'a; b' | API_KEY='' sh -s"),
    ("(API_KEY= rm -rf build)", "(API_KEY='' rm -rf build)"),
    ("echo $(API_KEY= rm -rf build)", "echo $(API_KEY='' rm -rf build)"),
    ("env -i API_KEY= rm -rf build", "env -i API_KEY='' rm -rf build"),
    ("# clean up\nAPI_KEY= rm -rf build", "# clean up\nAPI_KEY='' rm -rf build"),
    ("if API_KEY= make; then echo ok; fi", "if API_KEY='' make; then echo ok; fi"),
    ("API_KEY= # none\nrm -rf build", "API_KEY='' # none\nrm -rf build"),
    ("API_KEY=\n# clean up\nrm -rf build", "API_KEY=''\n# clean up\nrm -rf build"),
    ("API_KEY=", "API_KEY="),
    ("API_KEY=\n", "API_KEY=''\n"),
])
def test_the_card_names_the_program_after_an_empty_variable(command, shown):
    assert _card(command) == shown


@pytest.mark.parametrize("command", [
    f"API_KEY={SECRET} rm -rf build",
    f"API_KEY= {SECRET}",
    f"API_KEY = {SECRET}",
    f"API_KEY= {SECRET}=",
    f"API_KEY=\n{SECRET}\n",
    f"API_KEY=\n#{SECRET}",
    f"API_KEY= #{SECRET}\nrm -rf build",
    f"API_KEY= DB_PASSWORD={SECRET} rm -rf build",
    f"API_KEY=\nDB_PASSWORD={SECRET} rm -rf build",
    f"API_KEY= mysql --password={SECRET}",
    f"API_KEY= mysql --password {SECRET}",
    f"echo 'API_KEY= {SECRET}' >> .env",
    f"cat > .env <<EOF\nAPI_KEY=\nDB_PASSWORD={SECRET}\nEOF",
])
def test_the_card_still_masks_a_secret_near_an_empty_variable(command):
    assert SECRET not in _card(command)


@pytest.mark.parametrize("command", [
    "cat > .env <<EOF\nDB_PASSWORD= hunter2x\nEOF",
    'echo "DB_PASSWORD= hunter2x" >> .env',
    "echo 'DB_PASSWORD= hunter2x' >> .env",
    "echo DB_PASSWORD= hunter2x >> .env",
    "echo $(date) DB_PASSWORD= hunter2x >> .env",
    "echo `date` DB_PASSWORD= hunter2x >> .env",
    "pairs=(DB_PASSWORD= hunter2x)",
    "export DB_PASSWORD= hunter2x",
    "echo \"it's\" 'open\nDB_PASSWORD= hunter2x",
    "DB_PASSWORD=''hunter2x ls",
    "DB_PASSWORD= hunter2x++",
    "DB_PASSWORD= hunter2x*",
    "DB_PASSWORD= pa/hunter2x*",
    "DB_PASSWORD= ./hunter2x!",
    "DB_PASSWORD= /hunter2x*3",
    "DB_PASSWORD=\n/hunter2x*3\n",
    "DB_PASSWORD= '/hunter2x*3'",
    "DB_PASSWORD= hunter2x-g++",
    "DB_PASSWORD= hunter2xg++",
    "DB_PASSWORD= hunter2x/c++",
])
def test_a_short_password_the_shell_would_not_run_stays_masked(command):
    assert "hunter2x" not in _card(command)


def test_text_that_is_not_a_command_is_masked_as_before():
    text = "DB_PASSWORD= hunter2x"
    assert redact_approval_display(text) == _redact_approval_command(text) == redact_for_egress(text) == "DB_PASSWORD=***"


def test_a_registered_secret_is_masked_across_an_empty_variable():
    from agent.redact import clear_vault_redaction_values, register_vault_redaction_value
    register_vault_redaction_value("API_KEY= orchid lantern")
    try:
        assert "lantern" not in _card("API_KEY= orchid lantern")
    finally:
        clear_vault_redaction_values()


def test_a_long_command_is_shown_without_a_delay():
    code = (
        "import time\n"
        "from agent.redact import redact_approval_display\n"
        "command = 'echo ' + 'ab12' * 30_000 + ' | xxd -r -p > f; rm -r build'\n"
        "started = time.perf_counter()\n"
        "redact_approval_display(command, is_command=True)\n"
        "assert time.perf_counter() - started < 1.5\n"
    )
    env = {**os.environ, "PYTHONPATH": REPO_ROOT}
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60, cwd=REPO_ROOT, env=env)
