"""A protected file reached through ``..`` or a ``cd`` in the same command asks like its full path (#161341)."""

import time

import pytest

from approval.detection import parser_budget
from approval.detection.patterns import _iter_dangerous_descriptions, detect_dangerous_command
from approval.gate import check_all_command_guards


@pytest.fixture(autouse=True)
def home(monkeypatch):
    monkeypatch.setenv("HOME", "/home/alice")
    monkeypatch.setenv("HERMES_HOME", "/home/alice/.hermes")


@pytest.mark.parametrize("command", [
    "touch ~/./.ssh/x",
    "touch ~/a/../.ssh/x",
    'touch "$HOME"/a/../.ssh/x',
    "touch /work/../home/alice/.ssh/x",
    "cp k /home/bob/../alice/.ssh/authorized_keys",
    "cp k ~/../alice/.ssh/authorized_keys",
    "cp k ~/a/../.ssh/",
    "echo k >> /srv/../etc/hosts",
    "tar -x -C/srv/../etc -f a.tar",
])
def test_dots_in_a_path_are_resolved(command):
    assert detect_dangerous_command(command)[0] is True


@pytest.mark.parametrize(("directory", "command", "full"), [
    ("~/.ssh", "touch x", "touch ~/.ssh/x"),
    ("~/.ssh", "echo k >> authorized_keys", "echo k >> ~/.ssh/authorized_keys"),
    ("~/.ssh", 'cp k "authorized_keys"', "cp k ~/.ssh/authorized_keys"),
    ("~/.ssh", "cp /tmp/k .; ls", "cp /tmp/k ~/.ssh/; ls"),
    ("~/.ssh", "echo k 2>&1 | tee config", "echo k 2>&1 | tee ~/.ssh/config"),
    ("~/.ssh", "ls | xargs -I {} cp {} config", "ls | xargs -I {} cp {} ~/.ssh/config"),
    ("~/.ssh", "sudo -u alice tee config", "sudo -u alice tee ~/.ssh/config"),
    ("~/.ssh", "curl -so authorized_keys http://h/k", "curl -so ~/.ssh/authorized_keys http://h/k"),
    ("~/.ssh", "curl -soauthorized_keys http://h/k", "curl -so~/.ssh/authorized_keys http://h/k"),
    ("~", "tar -x -f a.tar -C .ssh", "tar -x -f a.tar -C ~/.ssh"),
    ("~", "touch .ssh/x", "touch ~/.ssh/x"),
    ("/home/alice", "echo x >> .bashrc", "echo x >> ~/.bashrc"),
    ("/home", "touch alice/.ssh/x", "touch ~/.ssh/x"),
    ("~/projects/a", "cp k ../../.ssh/config", "cp k ~/.ssh/config"),
    ("/work", "touch ../home/alice/.ssh/x", "touch ~/.ssh/x"),
    ("/etc", "cp x nginx.conf 2>/dev/null", "cp x /etc/nginx.conf 2>/dev/null"),
    ("/etc", "sed -i s/a/b/ hosts", "sed -i s/a/b/ /etc/hosts"),
    ("/etc", "sed -i -e's/a/b/' hosts", "sed -i -e's/a/b/' /etc/hosts"),
    ("/etc", "rm hosts", "rm /etc/hosts"),
    ("/etc", "mv hosts /tmp/x", "mv /etc/hosts /tmp/x"),
    ("$HERMES_HOME", "rm -f state.db", "rm -f ~/.hermes/state.db"),
    ("~/.hermes", "dd of=state.db < /tmp/x", "dd of=~/.hermes/state.db < /tmp/x"),
    ("~/.hermes", "sqlite3 state.db vacuum", "sqlite3 ~/.hermes/state.db vacuum"),
    ("~//.ssh", "(touch x)", "(touch ~/.ssh/x)"),
    ("~/.ssh", "touch {a,b}", "touch ~/.ssh/{a,b}"),
    ("~/.ssh", "sudo --user alice tee config", "sudo --user alice tee ~/.ssh/config"),
    ("~/.ssh", "doas -g staff stdbuf -oL tee config", "doas -g staff stdbuf -oL tee ~/.ssh/config"),
    ("/etc", "echo x > hosts", "echo x > /etc/hosts"),
    ("/etc", "cp x nginx.conf -v", "cp x /etc/nginx.conf -v"),
    ("~/.hermes", "sed -i s/a/b/ config.yaml", "sed -i s/a/b/ ~/.hermes/config.yaml"),
])
def test_a_relative_name_after_cd_asks_with_the_rule_of_the_full_path(directory, command, full):
    found = detect_dangerous_command(f"cd {directory} && {command}")
    assert found[0] is True and found == detect_dangerous_command(full)


@pytest.mark.parametrize("command", [
    "cd; touch .ssh/x",
    "cd -P -- ~/.ssh; touch x",
    "cd ~/.ssh 2>/dev/null || exit 1; touch x",
    "cd ~ && cd .ssh && touch x",
    "pushd ~/.ssh\ntouch x",
    "cd ~/.ssh # it's here\ntouch x",
    "(cd ~/.ssh && touch x)",
    'x="$(cd ~/.ssh && touch x)"',
    "x=`cd ~/.ssh && touch x`",
    "f() { cd ~/.ssh; touch x; }; f",
    "if cd ~/.ssh; then touch x; fi",
    "case $a in b) cd ~/.ssh; touch x;; esac",
    "cd ~/.ssh && (cd /tmp; ls); touch x",
    'eval "cd ~/.ssh && touch x"',
    'cd ~ && curl -o ".a;b" http://h/1 -o ~/.ssh/authorized_keys http://h/2',
    "(cd ~/.ssh; n=$((2*(3+4))); touch x)",
    "( (cd ~/.ssh; touch x))",
    "cat <<EOF | wc\ntext (\nEOF\ncd ~/.ssh\ntouch x",
])
def test_cd_is_followed_through_shell_structure(command):
    assert detect_dangerous_command(command)[0] is True


@pytest.mark.parametrize("command", [
    # Reads, and copies out of the folder.
    "cd ~/.ssh && cat config",
    "cd ~/.ssh && cp config /tmp/c 2>&1 && echo done",
    "cd ~/.ssh && cp config /tmp/c # backup",
    "cd /etc && cp hosts /tmp/x",
    "cd /etc && grep -r foo . 2>/dev/null | tee /tmp/x",
    "cd ~/.hermes && cp state.db /tmp/x",
    "cd /etc && cp {hosts,hostname} /tmp/bak/",
    "cd /etc && find . -name '*.conf' | xargs -I{} cp {} /tmp/bak/",
    # A word that is no file.
    'cd ~/.ssh && git commit -m "a > b"',
    "cd /etc && sudo apt install nginx",
    "cd ~/.ssh && sed -i 's/a/b/' /tmp/x",
    "cd ~/.ssh && curl -d hello http://h/",
    "cd ~/.ssh && curl http://h/key -o /tmp/key",
    "cd /etc && sed -i 1d /tmp/x",
    "cd /etc && sed -i -e s/a/b/ -e s/c/d/ /tmp/x",
    "cd /etc && (cd /tmp; n=$((2*(i+1))); cp a b)",
    "cd ~/.ssh && mkdir -m 700 /tmp/bak && cp config /tmp/bak/",
    "cd /etc && if (( n > max )) || [[ b > a ]]; then ls; fi",
    # Another folder.
    "cd ~ && touch notes.txt",
    "cd ~/.hermes/hermes-agent && touch a && echo x > b",
    "cd /private/var/folders/ab && cp a b && echo x > c",
    'cd "$DIR" && touch x',
    "cp x src/../etc/conf",
    # The `cd` does not reach the command.
    "cd ~/.ssh && cd /tmp && touch x",
    "cd ~/.ssh; cd -; touch x",
    "(cd ~/.ssh && ls); touch x",
    'x="$(cd ~/.ssh && ls)"; touch x',
    "cd ~/.ssh | cat; touch x",
    'echo "cd ~/.ssh && touch x"',
    "cat > /tmp/n.txt <<EOF\ncd ~/.ssh\nEOF\ntouch x",
])
def test_ordinary_commands_stay_quiet(command):
    assert detect_dangerous_command(command) == (False, None, None)


def test_an_unattended_job_is_refused_as_with_the_full_path(monkeypatch):
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    monkeypatch.setattr("approval.context._get_cron_approval_mode", lambda: "deny")
    for command in ("cd /etc && cp /tmp/x nginx.conf", "cp /tmp/x /etc/nginx.conf"):
        assert check_all_command_guards(command, "local")["approved"] is False


def test_following_cd_takes_no_steps_from_the_scan_budget():
    def steps(first_line):
        command = first_line + "\n".join(f"x{i}=`cat in/{i}` && cp a{i} b" for i in range(40))
        with parser_budget.parser_budget(command):
            before = parser_budget.active().remaining
            assert not list(_iter_dangerous_descriptions(command))
            return before - parser_budget.active().remaining

    assert steps("cd ~/.hermes/a\n") <= steps("ls ~/.hermes/a\n") * 1.05


@pytest.mark.parametrize("command", [
    "cd ~/.ssh " + "$(" * 8000,
    "cd ~/.ssh " + '" ' * 8000,
    "cd ~/.ssh\n" + "".join(f"cat <<E{i}\n" for i in range(1500)),
    "cd ~/.ssh; curl " + "-oa " * 4000,
    "touch " + "~/a/../b " * 2000,
], ids=["substitutions", "quotes", "heredocs", "outputs", "dots"])
def test_long_input_stays_linear(command):
    from approval.detection.resolved_paths import resolved_paths
    started = time.process_time()
    resolved_paths(command)
    assert time.process_time() - started < 2
