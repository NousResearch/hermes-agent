"""``>|`` (bash's noclobber-overriding redirect) writes like ``>``; the same characters as text do not."""

import pytest

from approval.detection.patterns import detect_dangerous_command, detect_hardline_command, disk_wipe


@pytest.mark.parametrize("command", [
    "echo k >| ~/.ssh/authorized_keys",
    "date >|'/etc/hosts'",
    "echo x >\\\n| /etc/sudoers",
    "cat f >| /dev/sda",
    "cat f >\\\n| /dev/sda",
    "bash -c 'cat f >| /dev/sda'",
    'echo "$(cat f >| /dev/sda)"',
    # A quote in a heredoc body does not quote the commands after it.
    "cat > n.md <<EOF\ndon't\nEOF\necho k >| ~/.ssh/authorized_keys",
    "cat > n.md <<EOF\ndon't\nEOF\ncat f >| /dev/sda",
    "cat > n.md <<'EOF' && echo ok\nit's\nEOF\necho k >| ~/.bashrc",
    "git commit -m \"$(cat <<'EOF'\n5\" it's\nEOF\n)\"\necho k >| ~/.bashrc",
    "x=$(cat <<'EOF'\nit's\nEOF\ncat f >| /dev/sda)",
])
def test_clobber_redirect_gets_the_plain_redirect_verdict(command):
    plain = command.replace("\\\n", "").replace(">|", ">")
    verdict = detect_hardline_command(command)[0], detect_dangerous_command(command)[0]
    assert verdict == (detect_hardline_command(plain)[0], detect_dangerous_command(plain)[0])
    assert verdict == (False, True)
    # Onto a disk, a person is asked every time and the card names it.
    assert disk_wipe(command) == disk_wipe(plain) == (("wipe raw block device", "/dev/sda") if "/dev/sda" in command else None)


@pytest.mark.parametrize("command", [
    "echo hi >| out.txt",
    "grep -P '>| /etc/passwd' file",
    "echo '>| /dev/sda'",
    "ls # >| /dev/sda",
    "cat > n.md <<'EOF'\nuse >| /dev/sda\nEOF",
    "cat > n.md <<'EOF' && echo ok\ndon't use >| /dev/sda\nEOF",
    "bash -c \"echo '>| /dev/sda'\"",
])
def test_clobber_characters_as_text_are_not_a_write(command):
    assert detect_hardline_command(command)[0] is False
    assert disk_wipe(command) is None
    # `bash -c` prompts on its own; the text must not add a finding to the others.
    assert detect_dangerous_command(command)[0] is command.startswith("bash -c")
