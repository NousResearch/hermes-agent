"""Credential flags with words in front of the name are masked where a command lists processes, and only there."""

import pytest

import agent.redact
from agent.redact import redact_terminal_output

SECRET = "Hunter2-" + "tulip"
PS = "bob  4242  0.0  0.1  9000  800 ?  Ssl  10:00  0:01 "


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr(agent.redact, "_REDACT_ENABLED", True)


LISTINGS = [
    "ps aux", "ps -ef", "/bin/ps aux", "sudo ps aux", "sudo -u bob ps -fp 42", "COLUMNS=500 ps aux", "ps aux | grep tool",
    "date; ps aux", "date\nps aux", "date && ps aux", "echo $(ps aux)", "ssh host ps aux", "ssh host 'ps aux'", "bash -c \"ps aux\"",
    "docker exec app ps aux", "kubectl exec pod -- ps aux", "watch -n 5 ps aux", "if true; then ps aux; fi", "pgrep x | xargs ps -fp",
    "pgrep -a tool", "pgrep -af tool", "cat /proc/42/cmdline", "tr '\\0' ' ' < /proc/$(pgrep -f tool)/cmdline", "xargs -0 < /proc/$PID/cmdline",
]
FLAGS = [
    "--docker-password {}", "--docker-password={}", "--network-secret {}", "--network-secret={}", "-db-password {}", "--smtp-pass {}",
    "--smtp-pass={}", "--registry-token {}", "--openai-api-key={}", "--aws-secret-access-key {}", "--s3-secret-key {}",
    "--db_password={}", "--DB-Password {}", "-Dspring.datasource.password={}", "--ServerApp.token={}", "--with-key-password={}",
    "--db-password '{}'", "--db-password=\"{}\"", "--password {}", "--ask-password --docker-password {}",
]


@pytest.mark.parametrize("command", LISTINGS)
def test_a_listing_is_masked(command):
    line = PS + "tool --user bob --docker-password {} --port 80\n"
    assert redact_terminal_output(line.format(SECRET), command) == line.format("***")


@pytest.mark.parametrize("flag", FLAGS)
def test_a_flag_is_masked(flag):
    line = PS + f"tool {flag} --port 80\n"
    assert redact_terminal_output(line.format(SECRET), "ps aux") == line.format("***")


@pytest.mark.parametrize("value", ["tulip", "$ecret9x", "482913", "/tulip", "-tulip"])
def test_a_password_needs_no_special_form(value):
    assert redact_terminal_output(f"{PS}tool --db-password={value} -v", "ps aux") == f"{PS}tool --db-password=*** -v"


@pytest.mark.parametrize("command, end", [("cat /proc/42/cmdline", "\0"), ("tr '\\0' '\\n' < /proc/42/cmdline", "\n")])
def test_the_arguments_of_one_process(command, end):
    text = end.join(["tool", "--docker-password", "{}", "--password", "{}", "--port", "80", ""])
    assert redact_terminal_output(text.format(SECRET, SECRET), command) == text.format("***", "***")


def test_a_match_that_grep_coloured_is_masked():
    shown = redact_terminal_output(f"{PS}tool --docker-\x1b[01;31mpassword\x1b[m {SECRET}", "ps aux | grep --color=always password")
    assert SECRET not in shown


@pytest.mark.parametrize("arguments", [
    "serve --max-tokens 4096", "serve --max-token 128000", "serve --eos-token </s> --bos-token [BOS]", "tool --ask-password db.kdbx",
    "tool --show-token=true", "chrome --password-store=basic", "gcloud run deploy --set-secrets=DB=db:latest",
    "openvpn --auth-user-pass /etc/openvpn/creds", "tool --google-credentials ~/creds.json", "tool --api-token /srv/token",
    "bash -c tool --db-password=\"$DB_PASSWORD\"", "bash -c tool --db-password ${PW}", "tool --docker-password", "tool --tokenizer bert",
    "tool --db-password --port 80", "kube-apiserver --service-account-key-file=/etc/kubernetes/sa.pub",
])
def test_other_arguments_stay(arguments):
    text = f"{PS}{arguments}\nroot 1 0 0 /sbin/init\n"
    assert redact_terminal_output(text, "ps aux") == text


@pytest.mark.parametrize("command", [
    "cat deploy.sh", "tool --help", "grep -rn password .", "cat /proc/cmdline", "git log -- ps", "ls /usr/share/ps", "cat ps.txt", "", None,
])
@pytest.mark.parametrize("text", [
    "aws rds create-db-instance --manage-master-user-password && echo done", "$cmd = 'tool --db-password='.$password.' '.$database;",
    "  --docker-password   Password for the registry",
])
def test_other_commands_stay(command, text):
    assert redact_terminal_output(text, command) == text


def test_the_setting_is_respected(monkeypatch):
    monkeypatch.setattr(agent.redact, "_redact_enabled", lambda: False)
    line = f"{PS}tool --docker-password {SECRET}"
    assert redact_terminal_output(line, "ps aux") == line
    assert SECRET not in redact_terminal_output(line, "ps aux", force=True)
