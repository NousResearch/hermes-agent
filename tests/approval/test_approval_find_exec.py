"""find -exec/-execdir actions are judged by the program they actually launch."""

import pytest

from approval.detection.patterns import detect_dangerous_command
from approval.detection.shell_commands import read_shell


@pytest.mark.parametrize("command", [
    r"find . -exec sudo rm {} \;",
    r"find . -exec sudo -nu root rm {} \;",
    r"find . -exec env 'MSG=a b' rm {} +",
    r"find . -exec env -S 'rm -f' {} \;",
    r"find . -exec flock + rm {} \;",
    r"find . 2>&1 -exec nice rm {} \;",
    r"find . \( -name a -o -name b \) -exec grep x {} \; -exec timeout 5 rm {} \;",
    r"ssh host 'find . -exec chmod +w {} \; -execdir doas /bin/rm {} +'",
    "ssh host <<'EOF'\nfind . -exec sudo rm {} +\nEOF",
    "cat <<'EOF' | ssh host 'cd app && bash -s'\nfind . -exec sudo rm {} +\nEOF",
    "bash -s <<'EOF'\nfind . -exec sudo rm {} +\nEOF",
    "bash -x <<'EOF'\nfind . -exec sudo rm {} +\nEOF",
    "bash +n <<'EOF'\nfind . -exec sudo rm {} +\nEOF",
    "bash -in <<'EOF'\nfind . -exec sudo rm {} +\nEOF",
    "ssh host \"sudo -i <<'EOF'\nfind . -exec sudo rm {} +\nEOF\"",
    "ssh host \"cat <<'EOF' | docker exec -i app sh\nfind . -exec sudo rm {} +\nEOF\"",
    "ssh host \"cat > d <<'EOF'\nfind . -exec sudo rm {} +\nEOF\nmv d e.sh; bash e.sh\"",
    "ssh host \"cat > n <<'EOF'\nit's\nEOF\nfind . -exec sudo rm {} +\"",
    # The shell runs `$(...)` and backticks of a body with an unquoted marker before any program reads it.
    "cat <<EOF\n$(find . -exec sudo rm {} +)\nEOF",
    "cat <<-EOF\n\tdon't `find . -exec sudo rm {} +` or `date -n`\n\tEOF",
    "cat <<EOF\n$((1 + $(find . -exec sudo rm {} +)))\nEOF",
    "cat <<EOF\n$( (cd app; ls)\nfind . -exec sudo rm {} +\n)\nEOF",
    "cat <<EOF\n$(echo \"$(find . -exec sudo rm {} +)\")\nEOF",
    "cat <<'A' <<B\nplain\nA\n$(find . -exec sudo rm {} +)\nB",
    "ssh host 'cat > notes.md' <<EOF\n$(find . -exec sudo rm {} +)\nEOF",
    "ssh host \"cat > notes.md <<'EOF'\n$(find . -exec sudo rm {} +)\nEOF\"",  # double quotes: expanded here, before the marker is read
    "git commit -m \"$(cat <<EOF\n$(find . -exec sudo rm {} +)\nEOF\n)\"",
    "cat <<EOF\n$(echo it's)\nEOF\nfind . -exec sudo rm {} +",
])
def test_a_wrapped_rm_in_any_action_asks_under_the_bare_spellings_key(command):
    assert detect_dangerous_command(command)[1] == detect_dangerous_command(r"find . -exec rm {} \;")[1]


@pytest.mark.parametrize("command", [
    "ssh host \"bash <<'EOF'\nfind . -exec sudo rm {} +\nEOF\"",
    "bash -c \"$(cat <<'EOF'\nfind . -exec sudo rm {} +\nEOF\n)\"",
])
def test_a_heredoc_a_carried_shell_runs_still_asks(command):
    """Under the older rule for a shell that reads a heredoc, which matches first."""
    assert detect_dangerous_command(command)[0] is True
    assert any(launched.from_find and launched.name == "rm"
               for _, commands in read_shell(command, remote=True) for launched in commands)


@pytest.mark.parametrize("command", [
    r"find . -exec grep rm {} + -exec sudo ls {} \;",
    r"find . -exec sudo -u rm cat {} +",
    r"find . -exec echo sudo rm {} \;",
    r"find . -name '*.sh' -exec bash -n {} \;",
    r"find . -name '*.py' -exec python3 {} \;",
    r"""find . -exec sh -c 'printf "%s\n" "$1"' sh {} \;""",
    r"find dir > '-exec' nice rm",
    r"git commit -m 'find . -exec sudo rm {} \;'",
    "ssh host 'git commit -F -' <<'EOF'\nfind . -exec sudo rm {} +\nEOF",
    "ssh host 'cd app; cat > notes.md' <<'EOF'\nfind . -exec sudo rm {} +\nEOF",
    "cat <<'EOF' | ssh host 'cat > notes.md'\nfind . -exec sudo rm {} +\nEOF",
    "bash -n <<'EOF'\nfind . -exec sudo rm {} +\nEOF",
    "sh -nv script <<'EOF'\nfind . -exec sudo rm {} +\nEOF",
    "ssh host 'bash -n' <<'EOF'\nfind . -exec sudo rm {} +\nEOF",
    "ssh host \"cat > notes.md <<'EOF'\nfind . -exec sudo rm {} +\nEOF\"",
    "ssh host \"cd app && git commit -F - <<'EOF'\nfind . -exec sudo rm {} +\nEOF\"",
    "su -c \"cat > notes.md <<'EOF'\nfind . -exec sudo rm {} +\nEOF\" app",
    "cat <<'EOF'\n$(find . -exec sudo rm {} +)\nEOF",
    "cat <<\\EOF\n`find . -exec sudo rm {} +`\nEOF",
    "cat <<EOF\n\\$(find . -exec sudo rm {} +) \\`find . -exec sudo rm {} +\\` $((1+2))\nEOF",
    "git commit -F - <<EOF\ndon't run\nfind . -exec sudo rm {} +\nbuilt $(git rev-parse HEAD) on `date`\nEOF",
    "cat <<EOF\n$(cat <<'X'\n$(find . -exec sudo rm {} +)\nX\n)\nEOF",
])
def test_searches_that_delete_nothing_do_not_ask(command):
    assert detect_dangerous_command(command)[0] is False


_RUN = 'find . -exec sudo rm {} +'


@pytest.mark.parametrize("substitution, runs", [
    ("$(cat <<< v1.2)", False), ("$(printf %s $((1<<2)))", False), ("$(echo 'a << b')", False),
    ("$(echo 'case x in y')", False), ("$(echo in case we log in)", False), ("$(cat <<X\nit's 1) or (2\nX\n)", False),
    ("$(case x in x) date;; y) date;; esac; RUN)", True), ("$(case x\n  in\n    x) date;; esac; RUN)", True),
    ("$(case x in x) echo esac;; y) date;; esac; RUN)", True),
    ("$( (case x in x) echo y;; esac); RUN)", True), ("$(cat <<X\nit's 1) or (2\nX\nRUN)", True),
    ("$(cat <<X\n$(RUN)\nX\n)", True), ("$(cat <<< v1.2; RUN)", True), ("$(echo $((1<<2)); RUN)", True),
    ("$(echo ${USER:-unknown}) (really)", False), ("$(echo ${x:-$(date)}) (really)", False),
    ("$(echo ${x:-$(RUN)})", True), ("$(echo ${USER}; RUN)", True),
    # Where the first substitution ends is unclear; a later one is still seen.
    ("$(case x in x) date;; esac)\nit's $(RUN)", True), ("$(case x in x) date;; esac) # $(RUN)", True),
    ("$(case x in x) date;; esac) it's $(case x in x) date;; esac) don't $(RUN)", True),
    ("$(case x in x) cat <<'X'\nit's )\nX\n;; esac; RUN)", True), ("$(echo ${x%)*}; RUN)", True),
    ("$(echo ${x#(}) it's (c $(RUN; case x in x) echo 'a)b';; esac)", True)])
def test_the_text_after_a_substitution_in_a_heredoc_is_not_code(substitution, runs):
    """What stands in the `$(...)` runs, the note around it does not. With a `case` in it the two are not told apart."""
    note = f"cat <<EOF\nBuilt {substitution.replace('RUN', _RUN)} today\n{_RUN}\n(example)\nEOF"
    assert detect_dangerous_command(note)[0] is runs


@pytest.mark.parametrize("reader, runs", [
    ("ash", True), ("fish", True), ("tcsh", True), ("sudo -i", True), ("sudo -i -u app", True), ("doas -s", True),
    ("fish -n", False), ("fish --no-execute", False), ("sudo -u app cat", False)])
def test_every_shell_runs_the_heredoc_it_reads(reader, runs):
    assert detect_dangerous_command(f"{reader} <<'EOF'\n{_RUN}\nEOF")[0] is runs
