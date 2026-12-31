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
    # The word a copy command writes to: its `-t DIR`, or the last one that is no option's value.
    ("/etc", "cp -t . /tmp/hosts", "cp -t /etc/ /tmp/hosts"),
    ("/etc", "cp -at nginx /tmp/a", "cp -at /etc/nginx /tmp/a"),
    ("/etc", "install --target-directory nginx /tmp/a", "install --target-directory /etc/nginx /tmp/a"),
    ("/etc", "cp /tmp/a hosts -S .bak", "cp /tmp/a /etc/hosts -S .bak"),
    ("/etc", "cp -- -S hosts", "cp -- -S /etc/hosts"),
    ("/etc", "install /tmp/a hosts -m u=rw", "install /tmp/a /etc/hosts -m u=rw"),
    ("~/.hermes", "rsync -t --timeout 5 /tmp/a state.db", "rsync -t --timeout 5 /tmp/a ~/.hermes/state.db"),
    # A wrapper's option with a value of its own.
    ("/etc", "sudo -Eu root tee hosts", "sudo -Eu root tee /etc/hosts"),
    ("/etc", "sudo -h host tee hosts", "sudo -h host tee /etc/hosts"),
    ("/etc", "timeout -s KILL 5 cp x hosts", "timeout -s KILL 5 cp x /etc/hosts"),
    ("/etc", "env --unset X tee hosts", "env --unset X tee /etc/hosts"),
    ("/etc", "xargs -a list -n 1 tee hosts", "xargs -a list -n 1 tee /etc/hosts"),
    ("/etc", "stdbuf -o L tee hosts", "stdbuf -o L tee /etc/hosts"),
    ("/etc", "sudo -S -p '' cp /tmp/a hosts", "sudo -S -p '' cp /tmp/a /etc/hosts"),
    ("/etc", "sudo -Hu git tee hosts", "sudo -Hu git tee /etc/hosts"),
    # Written before the shell goes back to another folder.
    ("/etc", "cp /tmp/a hosts & ls", "cp /tmp/a /etc/hosts & ls"),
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
    # Inside a part that runs in a process of its own.
    "{ cd /etc; cp /tmp/a hosts; } | cat",
    "printf x | (cd /etc; cp /tmp/a hosts)",
    "f() {\n  cd /etc\n  cp /tmp/a hosts\n}\nls",
    # The `cd` of the shell itself.
    "{ cd /etc; ls | wc -l; }; cp /tmp/a hosts",
    "cd /etc || { echo no; exit 1; }; cp /tmp/a hosts",
    "cd /etc || echo no | cat; cp /tmp/a hosts",
    "cd /etc || cd /tmp || exit 1; cp /tmp/a hosts",
    "cd /etc &&\nls && cp /tmp/a hosts",
    "ls & cd /etc && cp /tmp/a hosts",
    "cd /etc; ls & cp /tmp/a hosts",
    "files=()\nif cd /etc; then ls; fi\ncp /tmp/a hosts",
    # `<<` that starts no heredoc, and closing words the shell reads differently.
    "echo $[1<<2]\ncd ~/.ssh\ntouch x",
    "a[1<<2]=3\ncd ~/.ssh\ntouch x",
    "echo ${a[1<<2]}\ncd ~/.ssh\ntouch x",
    'cat <<\\"EOF\\"\nhi\n"EOF"\ncd ~/.ssh\ntouch x',
    "cat <<\\\\EOF\nhi\n\\EOF\ncd ~/.ssh\ntouch x",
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
    "cd /etc && cp -t /tmp/bak hosts hostname",
    "cd /etc && cp -t/tmp/bak hosts hostname",
    "cd /etc && cp --target-directory /tmp/bak hosts hostname",
    "cd /etc && cp --target-directory=/tmp/bak hosts hostname",
    "cd /etc && cp -at /tmp/bak hosts hostname",
    "cd /etc && cp -rt/tmp/bak hosts hostname",
    "cd /etc && install -Dt /tmp/bak hosts hostname",
    "cd /etc && cp -b hosts /tmp/hosts -S .bak",
    "cd /etc && cp hosts /tmp/bak --suffix .bak",
    "cd /etc && install hosts /tmp/hosts -m u=rw",
    "cd /etc && install hosts /tmp/bak -o root",
    "cd /etc && install hosts /tmp/bak --strip-program strip",
    "cd ~/.ssh && ln -s config `mktemp -d`",
    "cd ~/.ssh && ln -srt /tmp/links config",
    "cd ~/.hermes && rsync -at . /tmp/bak/ --exclude sessions",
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
    "cd /etc && echo $[ n > max ]",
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
    "cat > /tmp/n.txt <<EOF && ls\ncd /etc && cp a b\ncp a b\nEOF",
    "cd /etc && ls & cp a b",
    "cd /etc && ls > /tmp/x 2>&1 & cp a b",
    "{ cd /etc && ls; } & cp a b",
    "{ cd /etc; ls; } | wc -l; cp a b",
    "{ cd /etc; ls; } > hosts",
    "if cd /etc; then ls; fi | wc -l; cp a b",
    "printf x | cd /etc; cp a b",
    "inspect() { cd /etc; ls; }; cp a b",
    "function inspect {\n  cd /etc\n  ls\n}\ncp a b",
    "cat > /tmp/n.txt <<EOF\r\ncd /etc\r\ncp a b\r\nEOF\r\n",
    "cd /etc/hosts || cp a b",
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
    "cd ~/.ssh\n" + "cd a; touch x\n" * 8000,
], ids=["substitutions", "quotes", "heredocs", "outputs", "dots", "folders"])
def test_long_input_stays_linear(command):
    from approval.detection.resolved_paths import resolved_paths
    started = time.process_time()
    resolved_paths(command)
    assert time.process_time() - started < 2
