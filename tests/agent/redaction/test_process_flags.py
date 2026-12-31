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
    "ps aux", "ps -ef", "/bin/ps aux", "\\ps aux", "sudo ps aux", "/usr/bin/sudo -u bob ps -fp 42", "COLUMNS=500 ps aux", "ps aux | grep tool",
    "date; ps aux", "date\nps aux", "date && ps aux", "date | ps aux", "{ ps aux; }", "echo $(ps aux)", "OUT=$(ps aux); echo \"$OUT\"",
    "diff <(ps aux) old.txt", "ssh -p 22 host ps aux", "ssh host 'date; ps aux | grep tool'", "bash -lc \"ps aux\"", "docker exec app ps aux",
    "docker compose exec -T app sh -c 'ps aux'", "kubectl exec pod -- ps aux", "watch -n 5 ps aux", "if true; then ps aux; fi",
    "pgrep x | xargs ps -fp", "timeout 5 ps aux", "command ps aux", "pgrep -a tool", "pgrep -lf tool", "pgrep --list-full tool",
    "docker-compose exec app ps aux", "docker run --rm --pid=host alpine ps aux", "sudo docker exec app ps aux", "sudo -u git ps aux",
    "OUT=$(ps -fp $(pgrep tool)); echo \"$OUT\"", "echo \"$(ps aux | grep -E '(a|b)')\"", "OUT=`ps aux`; echo \"$OUT\"", "echo $(ps)",
    "tr '\\0' ' ' < /proc/$(pgrep -f tool | head -1)/cmdline", "cat /proc/`pgrep -f tool | head -1`/cmdline | tr '\\0' ' '",
    "cat /proc/42/cmdline", "tr '\\0' ' ' < /proc/$(pgrep -f tool)/cmdline", "xargs -0 < /proc/$PID/cmdline",
    "for p in /proc/[0-9]*; do\n  tr '\\0' ' ' < \"$p/cmdline\"\n  echo\ndone",
]
FLAGS = [
    "--docker-password {}", "--docker-password={}", "--network-secret {}", "--network-secret={}", "-db-password {}", "--smtp-pass {}",
    "--smtp-pass={}", "--registry-token {}", "--openai-api-key={}", "--aws-secret-access-key {}", "--s3-secret-key {}", "--secret-key {}", "--secret-key={}",
    "--azure-account-key {}", "--vpn-passphrase {}", "--db-passwd {}", "--api-bearer {}", "--smtp-credentials {}",
    "--db_password={}", "--DB-Password {}", "-Dspring.datasource.password={}", "--ServerApp.token={}", "--with-db-password {}",
    "--db-password '{} x'", "--db-password=\"{}\\\" x\"", "--password {}", "--ask-password --docker-password {}",
]


@pytest.mark.parametrize("command", LISTINGS)
def test_a_listing_is_masked(command):
    line = PS + "tool --user bob --docker-password {} --port 80\n"
    assert redact_terminal_output(line.format(SECRET), command) == line.format("***")


@pytest.mark.parametrize("flag", FLAGS)
def test_a_flag_is_masked(flag):
    line = PS + f"tool {flag} --port 80\n"
    assert redact_terminal_output(line.format(SECRET), "ps aux") == line.replace("{} x", "{}").replace("{}\\\" x", "{}").format("***")


@pytest.mark.parametrize("value", ["tulip", "$ecret9x", "482913", "/tulip", "-tulip", "tu.lip"])
def test_a_password_needs_no_special_form(value):
    assert redact_terminal_output(f"{PS}tool --db-password={value} -v", "ps aux") == f"{PS}tool --db-password=*** -v"


@pytest.mark.parametrize("command, end", [("cat /proc/42/cmdline", "\0"), ("tr '\\0' '\\n' < /proc/42/cmdline", "\n")])
def test_the_arguments_of_one_process(command, end):
    text = end.join(["tool", "--docker-password", "{}", "--password", "{}", "--ask-password", "--db-password", "--port", "80", ""])
    assert redact_terminal_output(text.format(SECRET, SECRET), command) == text.format("***", "***")


def test_a_match_that_grep_coloured_is_masked():
    shown = redact_terminal_output(f"{PS}tool --docker-\x1b[01;31mpassword\x1b[m {SECRET}", "ps aux | grep --color=always password")
    assert SECRET not in shown


@pytest.mark.parametrize("command", ["ps aux", "tr '\\0' ' ' < /proc/42/cmdline"])
@pytest.mark.parametrize("arguments", [
    "serve --max-tokens 4096", "serve --max-token 128000", "serve --eos-token </s> --bos-token [BOS]", "tool --ask-password db.kdbx",
    "tool --show-token=true", "chrome --password-store=basic", "gcloud run deploy --set-secrets=DB=db:latest", "tool --min-pass 8",
    "openvpn --auth-user-pass /etc/openvpn/creds", "tool --google-credentials ~/creds.json", "tool --api-token token.txt",
    "nginx-ingress -default-server-tls-secret=nginx-ingress/default-server-secret -v=1", "bench --cost-per-token 0.002",
    "docker build --secret id=npmrc,src=/home/bob/.npmrc -t app .", "podman run --build-secret id=npmrc,src=.npmrc app",
    "bash -c tool --db-password=\"$DB_PASSWORD\"", "bash -c tool --db-password ${PW}", "tool --docker-password", "tool --tokenizer bert",
    "bash -c mysql --password=$pw --user=root", "bash -c tool --docker-password=$password; echo", "tool --db-password --port 80", "apiserver --service-account-key-file=/etc/sa.pub",
    "helm repo add --pass-credentials bitnami https://charts.example.com",
])
def test_other_arguments_stay(arguments, command):
    text = f"{PS}{arguments}\nroot 1 0 0 /sbin/init\n"
    assert redact_terminal_output(text, command) == text


@pytest.mark.parametrize("command", [
    "cat deploy.sh", "tool --help", "grep -rn password .", "cat /proc/cmdline", "git log -- ps", "ls /usr/share/ps", "cat ps.txt", "", None,
    "grep -rnE \"docker|ps\" src", "rg 'ps -ef' src", "LC_ALL=C grep -rn ps docs", "sudo grep ps run.php", "find . -name '*.sh' | xargs grep ps",
    "xargs grep 'ps aux' < files", "git log -p --grep=\"ps\"", "git commit -m \"ps output\"", "docker ps", "docker compose ps", "sudo docker ps", "sudo docker compose ps",
    "cat > watch.sh <<'EOF'\nPID=$(ps aux | grep tool)\nEOF\ncat docs.md",
    "kubectl logs -n ps app", "grep -rn \"/proc/1/cmdline\" src", "kill $(pgrep tool); cat run.php", "cat $dir/cmdline",
    "cat > a.py <<EOF\nps = argparse.ArgumentParser()\nEOF\ncat run.php",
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


def test_an_open_quote_is_read_in_one_pass():
    line = PS + 'bash -c tool --tls-secret "BEGIN' + r"\nAb1" * 5_000
    assert len(redact_terminal_output(line, "ps aux")) < len(PS) + 60  # masked, and in no more than linear time
