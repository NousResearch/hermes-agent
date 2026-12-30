"""``xargs`` launches its argument as a command, so a ``-c`` payload behind it needs approval. Detection-only strings."""
import pytest

from approval.detection.patterns import detect_dangerous_command, detect_hardline_command


@pytest.mark.parametrize("command", [
    'xargs -I{} sh -c "{}" < f',
    "xa''rgs -I{} sh -c x",
    "x\\\nargs -I{} sh -c x",
    "find . -print0 | xargs -0 -n1 bash -c 'echo $0'",
    "xargs -n 1 python3 -c 'print(1)'",
    'echo "$(xargs -I{} sh -c "{}" < f)"',
])
def test_interpreter_launched_by_xargs_needs_approval(command):
    assert detect_dangerous_command(command)[0] is True


@pytest.mark.parametrize("command", [
    "ls | xargs -n1 echo",
    "find . -name '*.py' | xargs grep -l foo",
    "echo 'a|b' | xargs grep -rnP",  # the pattern arrives on stdin
    "cat patterns | xargs grep -P",
    "xargs -I sh echo -c",  # `sh` is -I's placeholder here, not a program
    "xargs --version",
])
def test_plain_xargs_stays_unflagged(command):
    assert detect_hardline_command(command) == (False, None)
    assert detect_dangerous_command(command) == (False, None, None)


def test_xargs_as_a_wrapper_does_not_widen_the_hardline_floor():
    assert detect_hardline_command('ls | xargs echo "> /dev/sda"') == (False, None)


@pytest.mark.parametrize("command", [
    "xargs -I{} echo reboot",
    "ls | xargs -n1 echo",
    "xargs echo shutdown",
    "xargs -I reboot echo",
    "find . | xargs grep reboot",
])
def test_xargs_operands_are_not_hardline_commands(command):
    assert detect_hardline_command(command) == (False, None)


@pytest.mark.parametrize("command", ["xargs reboot", "xargs -- reboot", "pgrep -f worker | xargs kill -1"])
def test_xargs_hardline_verdicts_are_kept(command):
    assert detect_hardline_command(command)[0] is True
