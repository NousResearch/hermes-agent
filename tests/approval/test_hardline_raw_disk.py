"""Erasing, formatting or overwriting a disk asks a person every time; other data written to one is an ordinary prompt.

Commands here are only classified, never run.
"""

import threading
from unittest.mock import MagicMock

import pytest

from approval import context as approval_context
from approval import gate
from approval import smart as approval_smart
from approval.detection.raw_disk import DISK_WIPE_DESCRIPTIONS
from approval.gate import (
    check_all_command_guards, check_preconfirmed_command_guards, detect_dangerous_command, detect_hardline_command)
from hermes_cli.approvals_test import evaluate_command

SESSION = "disk-wipe"
WIPE = "wipefs -a /dev/sdb"
every_wipe = pytest.mark.parametrize("wipe", [
    WIPE, "mkfs.ext4 /dev/sdb", "sudo dd if=x.iso of=/dev/sdb bs=4M", "xz -dc x | dd of=/dev/sdb", "cat x > /dev/sdb"])


@pytest.fixture
def person(monkeypatch):
    """An interactive CLI user under manual approvals. Call it to set the mode; ``person.answers`` answers."""
    mode = {"value": "manual"}
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: mode["value"])
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    for name in ("HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE", "HERMES_CRON_SESSION",
                 "HERMES_SINGLE_QUERY_SESSION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION)
    token = approval_context.set_current_session_key(SESSION)
    gate._permanent_approved.clear()
    gate.clear_session(SESSION)

    def set_mode(value):
        mode["value"] = value
    set_mode.answers = MagicMock(return_value="once", spec=["__call__"])
    yield set_mode
    gate._permanent_approved.clear()
    gate.clear_session(SESSION)
    approval_context.reset_current_session_key(token)


def _guard(command, person, env="local"):
    return check_all_command_guards(command, env, approval_callback=person.answers)


@pytest.mark.parametrize("command", [
    "wipefs -af /dev/sda",
    "env -i wipefs --all /dev/nvme0n1",
    "timeout 5 /usr/sbin/blkdiscard /dev/sda",
    "sgdisk -og /dev/sda",
    "nice -n 10 sgdisk --zap-all /dev/sda",
    "shred -n 1 -z '/dev/sda'",
    "mke2fs -t ext4 /dev/sda1",
    "mkswap -L swap /dev/mapper/vg-swap",
    "mke2fs /dev/ubuntu-vg/ubuntu-lv",
    "wipefs --al /dev/sda",
    "newfs_hfs /dev/disk2",
    "diskutil quiet eraseDisk JHFS+ X disk0",
    "ls; if true; then wipefs -a /dev/sda; fi",
    "ssh host uptime; bash <<'EOF'\nwipefs -a /dev/sda\nEOF",
    "ssh host <<'A' && bash <<'B'\nuptime\nA\nwipefs -a /dev/sda\nB",
    "bash -c \"$(cat <<'EOF'\nwipefs -a /dev/sda\nEOF\n)\"",
    "sudo mkfs.xfs -f /dev/nvme0n1",
    "bash -c 'mkfs -t vfat /dev/sda1'",
    "dd of=/dev/nvme0n1 if=x.iso",
    "> /dev/sda",
])
def test_erasing_a_disk_asks_even_under_yolo(command, person, monkeypatch):
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", True)
    assert _guard(command, person)["user_approved"] is True
    person.answers.assert_called_once()
    assert person.answers.call_args.args[0] == command
    assert detect_dangerous_command(command)[1] in DISK_WIPE_DESCRIPTIONS


@pytest.mark.parametrize("command,asks", [
    ("bash -n <<'EOF'\nwipefs -a /dev/sda\nEOF", False),  # only checks the syntax
    ("ssh host \"cat > notes.md <<'EOF'\nwipefs -a /dev/sda\nEOF\n\"", False),
    ("bash -c \"cat > notes.md <<'EOF'\nwipefs -a /dev/sda\nEOF\n\"", False),
    ("bash <<EOF\nwipefs -a /dev/sda\nEOF", True),
    # The shell runs `$(...)` and backticks of a body with an unquoted marker before any program reads it.
    ("cat <<EOF\n$(wipefs -a /dev/sda)\nEOF", True),
    ("cat <<-EOF\n\tdon't `wipefs -a /dev/sda` or `date -n`\n\tEOF", True),
    ("cat <<EOF\n$((1 + $(wipefs -a /dev/sda)))\nEOF", True),
    ("cat <<EOF\n$( (cd app; ls)\nwipefs -a /dev/sda\n)\nEOF", True),
    ("cat <<EOF\n$(echo \"$(wipefs -a /dev/sda)\")\nEOF", True),
    ("cat <<'A' <<B\nplain\nA\n$(wipefs -a /dev/sda)\nB", True),
    ("ssh host 'cat > notes.md' <<EOF\n$(wipefs -a /dev/sda)\nEOF", True),
    ("ssh host \"cat > notes.md <<'EOF'\n$(wipefs -a /dev/sda)\nEOF\"", True),  # double quotes: expanded here, before the marker is read
    ("git commit -m \"$(cat <<EOF\n$(wipefs -a /dev/sda)\nEOF\n)\"", True),
    ("cat <<EOF\n$(echo it's)\nEOF\nwipefs -a /dev/sda", True),
    ("cat <<'EOF'\n$(wipefs -a /dev/sda)\nEOF", False),
    ("cat <<\\EOF\n`wipefs -a /dev/sda`\nEOF", False),
    ("cat <<EOF\n\\$(wipefs -a /dev/sda) \\`wipefs -a /dev/sda\\` $((1+2))\nEOF", False),
    ("git commit -F - <<EOF\ndon't run\nwipefs -a /dev/sda\nbuilt $(git rev-parse HEAD) on `date`\nEOF", False),
    ("cat <<EOF\n$(cat <<'X'\n$(wipefs -a /dev/sda)\nX\n)\nEOF", False),
    ("ssh host 'cat <<EOF\n$(wipefs -a /dev/sda)\nEOF'", False),  # single quotes: the host runs it
])
def test_heredoc_text_asks_only_when_a_shell_runs_it(command, asks, person, monkeypatch):
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", True)  # leaves only the disk question; `bash -c` has its own prompt
    assert _guard(command, person)["approved"] is True
    assert person.answers.call_count == asks


@pytest.mark.parametrize("command", [
    "mke2fs -L -n /dev/sdb",
    "mke2fs -FL -n /dev/sdb",
    "mke2fs -- /dev/sdb -n",
    "wipefs -a -t -n /dev/sdb",
    "wipefs --all --types -n /dev/sdb",
    "wipefs --all --typ --no-act /dev/sdb",
    "sgdisk -c -P -Z /dev/sdb",
    "sgdisk --change-name --pretend --zap-all /dev/sdb",
    "sgdisk -C -Z /dev/sdb",  # -C takes no value
    "blkdiscard -o -h /dev/sdb",
    "shred --iterations --help /dev/sdb",
    "shred --random-source /dev/sdc /dev/sdb",
    "mkswap -L -h /dev/sdb",
    "newfs_msdos -v -N /dev/sdb",
    "newfs_hfs -v -N /dev/sdb",
])
def test_an_options_value_is_neither_a_rehearsal_flag_nor_the_disk(command, person):
    _guard(command, person)
    assert person.answers.call_args.args[1].endswith("block device: /dev/sdb")


@pytest.mark.parametrize("command", [
    "mke2fs -L data -n /dev/sdb",
    "mke2fs -nL data /dev/sdb",
    "mke2fs -Dn /dev/sdb",
    "mke2fs /dev/sdb -n",
    "wipefs -a -b -n /dev/sdb",
    "wipefs --all --types ext4 --no-act /dev/sdb",
    "sgdisk -Z -t 1:8300 -P /dev/sdb",
    "sgdisk -C -P -Z /dev/sdb",
    "blkdiscard -f -h /dev/sdb",
    "shred --random-s /dev/sdb notes.txt",
    "newfs_hfs -s -v Data -N /dev/sdb",
    "newfs_msdos -F 32 -N /dev/sdb",
])
def test_a_rehearsal_next_to_options_with_values_still_runs(command, person):
    assert _guard(command, person)["approved"] is True
    person.answers.assert_not_called()


def test_one_guard_pass_reads_the_command_for_wipe_tools_once(person, monkeypatch):
    from approval.detection import patterns

    scan = MagicMock(side_effect=patterns.tool_wipes)
    monkeypatch.setattr(patterns, "tool_wipes", scan)
    assert _guard(WIPE, person)["approved"] is True
    person.answers.assert_called_once()
    scan.assert_called_once()


@pytest.mark.parametrize("command,disks", [
    ("wipefs -a /dev/sda && mkfs.ext4 /dev/sdb1", "/dev/sda, /dev/sdb1"),
    ("mkfs.btrfs -L Data /dev/sda /dev/sdb", "/dev/sda, /dev/sdb"),
    ("dd if=/dev/sdc of=/dev/sda; dd if=x of=/dev/sdb", "/dev/sda, /dev/sdb"),
    ("cat x > /dev/sda; cat y >/dev/nvme0n1p2", "/dev/sda, /dev/nvme0n1p2"),
    ("mkfs.ext4 -L root /dev/mapper/vg-Home", "/dev/mapper/vg-Home"),
    ("mkfs.ext4 Disk.img", "Disk.img"),
    ("mkfs.ext4 --help", "no disk named"),
    ("mkfs.ext4 'My Disk.img'", "My Disk.img"),
    ("mkfs.ext4 disk.img 4096", "disk.img"),
    ("sudo mkfs.ext4 -b 4096 'My Disk.img' 10M", "My Disk.img"),
    ("mkfs.ext4 -L 'My Data' /dev/sda1 4096", "/dev/sda1"),
    # A quoted payload that starts on its own line: the closing quote belongs to the shell around it.
    ('sh -c "\nmkfs.ext4 /dev/sda" && echo "hi"', "/dev/sda"),
    # `İ` lowercases to two characters.
    ("cat İstanbul.img > /dev/sdb1", "/dev/sdb1"),
    ("cat Istanbul.img > /dev/sdb1", "/dev/sdb1"),
    ("mkfs.ext4 İstanbul.img", "İstanbul.img"),
    ("echo İmaj; cat x.img > /dev/sda", "/dev/sda"),
    ("echo 'İmaj İyi'; mkfs.ext4 /dev/sda", "/dev/sda"),
    ("echo 'İmaj'; dd if=x.img of=/dev/sda", "/dev/sda"),
    (f"echo '{chr(0x130) * 12}'; mkfs /dev/sda; mount /dev/sdb1 /mnt", "/dev/sda"),
])
def test_the_card_names_every_disk_written(command, disks, person):
    _guard(command, person)
    assert person.answers.call_args.args[0] == command
    assert person.answers.call_args.args[1].endswith(f"block device: {disks}")


@every_wipe
@pytest.mark.parametrize("bypass", ["manual", "off", "yolo", "session yolo", "allowlist", "smart"])
def test_only_a_person_approves_a_wipe_one_run_at_a_time(bypass, wipe, person, monkeypatch):
    guardian = MagicMock(return_value="approve")
    monkeypatch.setattr(approval_smart, "_smart_approve", guardian)
    if bypass in ("manual", "off", "smart"):
        person(bypass)
    elif bypass == "yolo":
        monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", True)
    elif bypass == "session yolo":
        gate.enable_session_yolo(SESSION)
    else:
        gate.load_permanent({wipe, wipe.split()[0] + " *", "disk copy", "format filesystem", "write to block device",
                             *DISK_WIPE_DESCRIPTIONS})
    person.answers.return_value = "always"  # an old client that still offers it
    for _ in range(2):
        assert _guard(wipe, person)["approved"] is True
    assert person.answers.call_count == 2
    command, description = person.answers.call_args.args[:2]
    assert command == wipe and "/dev/sdb" in description
    assert person.answers.call_args.kwargs["allow_session"] is False
    assert person.answers.call_args.kwargs["allow_permanent"] is False
    person.answers.return_value = "deny"
    assert _guard(wipe, person)["approved"] is False
    guardian.assert_not_called()
    dry_run = evaluate_command(wipe)
    assert dry_run["verdict"] == "ask-approval" and "/dev/sdb" in dry_run["rule"]


@every_wipe
def test_a_chat_card_shows_the_command_and_disk_and_offers_once_or_deny(wipe, person, monkeypatch):
    gate.enable_session_yolo(SESSION)
    monkeypatch.delenv("HERMES_INTERACTIVE")
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    cards = []

    def notify(card):
        cards.append(card)
        threading.Thread(target=gate.resolve_gateway_approval, args=(SESSION, "session")).start()
    gate.register_gateway_notify(SESSION, notify)
    try:
        assert check_all_command_guards(wipe, "local")["approved"] is True
        assert check_all_command_guards(wipe, "local")["approved"] is True
    finally:
        gate.unregister_gateway_notify(SESSION)
    assert len(cards) == 2  # a "session" answer covered one run
    assert cards[0]["command"] == wipe and "/dev/sdb" in cards[0]["description"]
    assert cards[0]["allow_session"] is False and cards[0]["allow_permanent"] is False


@every_wipe
@pytest.mark.parametrize("marker", ["HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", None])
@pytest.mark.parametrize("bypass", ["approve", "yolo"])
def test_a_wipe_is_refused_where_nobody_can_answer(marker, bypass, wipe, person, monkeypatch):
    monkeypatch.delenv("HERMES_INTERACTIVE")
    if marker:
        monkeypatch.setenv(marker, "1")
    if bypass == "yolo":
        monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", True)
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "approve")
    monkeypatch.setattr(approval_context, "_get_single_query_approval_mode", lambda: "approve")
    gate.load_permanent({wipe, *DISK_WIPE_DESCRIPTIONS})
    refused = _guard(wipe, person)
    assert refused["approved"] is False and not refused.get("hardline")
    assert "no human is present" in refused["message"] and "interactive chat" in refused["message"]
    person.answers.assert_not_called()
    assert _guard("rm -rf build", person)["approved"] is True
    assert "erases a disk" in check_preconfirmed_command_guards(wipe, "local")["message"]


@every_wipe
def test_an_automatic_answerer_is_not_a_person(wipe, person):
    person.answers = lambda *_a, **_k: "once"
    person.answers._is_auto_approve = True
    assert _guard(wipe, person)["approved"] is False


@pytest.mark.parametrize("command", [
    "adb shell recovery --wipe_data",
    "adb shell wipefs /dev/block/sda",
    "adb shell wipefs -a /dev/block/sda",
    "fastboot erase userdata",
    "fastboot -w",
    "ssh host 'wipefs -a /dev/sdb'",
    "ssh host 'mkfs.ext4 /dev/sdb1'",
    "adb shell dd if=x of=/dev/block/sda",
    "wipefs -a disk.img",
    "mkswap /swapfile",
    "blkdiscard /dev/loop0",
    "shred -u /dev/virtio-ports/org.example.port",
])
def test_other_machines_phones_and_images_run_without_a_question(command, person, monkeypatch):
    assert _guard(command, person)["approved"] is True
    monkeypatch.delenv("HERMES_INTERACTIVE")
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    assert _guard(command, person)["approved"] is True
    person.answers.assert_not_called()


def test_an_isolated_container_runs_a_wipe_and_a_remote_terminal_asks(person):
    assert _guard(WIPE, person, env="docker")["approved"] is True
    person.answers.assert_not_called()
    assert _guard(WIPE, person, env="ssh")["approved"] is True
    person.answers.assert_called_once()


@pytest.mark.parametrize("command", [
    "rm -rf /etc",
    "format C:",
    "Clear-Disk -Number 1",
    "mkfs.ext4 /dev/sdb1 && reboot",
    "reboot; dd if=x.iso of=/dev/sda",
    "cat x > /dev/nvme0n1; rm -rf /",
])
def test_the_blocklist_still_refuses_alone_or_next_to_a_disk_command(command, person):
    assert _guard(command, person)["hardline"] is True
    person.answers.assert_not_called()


def test_a_deny_rule_wins_over_the_question(person, monkeypatch):
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "deny": ["mkfs*"]})
    assert _guard("mkfs.ext4 /dev/sdb1", person)["user_deny"] is True
    person.answers.assert_not_called()


@every_wipe
def test_the_direct_shell_route_has_no_prompt_so_it_refuses(wipe, monkeypatch):
    from tui_gateway import server

    # A regression here must fail the test, never start the command.
    monkeypatch.setattr(server, "_captured_exec", MagicMock(side_effect=AssertionError("command reached the shell")))
    reply = server._methods["shell.exec"]("1", {"command": wipe})
    assert "block device: /dev/sdb" in reply["error"]["message"] and "Use the agent" in reply["error"]["message"]


@pytest.mark.parametrize("command", [
    "wipefs /dev/sda",
    "wipefs -an /dev/sda",
    "wipefs -a --no-a /dev/sda",
    "shred --random-source /dev/sda notes.txt",
    "shred -u /dev/shm/key",
    "dd if=/dev/zero of=/dev/shm/x",
    "sgdisk --pretend -Z /dev/sda",
    "sgdisk -p /dev/nvme0n1",
    "blkdiscard --help /dev/sda",
    "shred -u ~/dev/sdk/token.json # not /dev/sda",
    "mke2fs -n /dev/sda1",
    "mke2fs -t ext4 disk.img",
    "mkswap /dev/loop0",
    "newfs_hfs -N /dev/disk2",
    "diskutil info disk0",
    "diskutil eraseVolume HFS+ RAMDisk $(hdiutil attach -nomount ram://4096)",
    "dd if=/dev/disk0 of=backup.img",
    "cp /dev/nvme0n1 backup.img",
    "smartctl -a /dev/nvme0n1 | tee smart.txt",
    "command -v wipefs -a /dev/sda",
    'echo "wipefs -a /dev/sda; cat x > /dev/disk0"',
    'echo hello \\> "/dev/disk0"',
    "git commit -m 'refuse wipefs -a /dev/sda\nwipefs -a /dev/sda'",
    "cat > docs/ssh/notes.md <<'EOF' # bash\nwipefs -a /dev/sda\ncat x > /dev/disk0\nEOF",
    "git commit -F - <<'EOF' && ssh host deploy\nrefuse this:\nwipefs -a /dev/sda\nEOF",
    "ssh host 'git commit -F -' <<'EOF'\nwipefs -a /dev/sda\nEOF",
    "ssh host 'cd app; cat > d.sh && bash d.sh' <<'EOF'\nwipefs -a /dev/sda\ncat x > /dev/disk0\nEOF",
    "cat <<'EOF' | ssh host 'cd app && bash -s'\nwipefs -a /dev/sda\nEOF",
    "ssh host <<'EOF'\nwipefs -a /dev/sda\nEOF",
    "cp -t backups /dev/nvme0n1",
    "cp -vtbackups /dev/nvme0n1",
    "install -m 600 --target-directory out /dev/nvme0n1",
    "mv --target=out /dev/disk4",
    "tar c src | dd of=/dev/rmt/0",
    "cat msg > /dev/virtio-ports/org.example.port",
])
def test_reads_rehearsals_images_and_text_still_run(command):
    assert detect_hardline_command(command)[0] is False
    if not command.startswith("dd "):  # `dd if=` prompts, as before
        assert detect_dangerous_command(command)[0] is False


@pytest.mark.parametrize("command", [
    "dd if=x.iso of=/dev/rdisk4 bs=1m",
    "dd if=x.iso of=/dev/disk/by-id/usb-Card",
    "dd if=x.img of=/dev/vg0/vm-disk",
    "dd if=backup.tar of=/dev/rmt/0",
    "dd if=message of=/dev/virtio-ports/org.example.port",
    'dd if=x.iso of="/dev/sda"',
    "xz -dc x.xz | dd of=/dev/rdisk4",
    'cat x > "/dev/disk0"',
    "cat x >| /tmp/../dev/dm-0",
    "bash -c 'cat x > /dev/disk/by-id/ata-Samsung'",
    "cp x.img /dev/nvme0n1",
    "cp -S .t x.img /dev/nvme0n1",
    "cp x.img /dev/nvme0n1 --no-preserve mode",
    "cp x.img /dev/nvme0n1 -S .bak",
    "install x.img /dev/nvme0n1 --mode 600",
    "cp -- -t /dev/nvme0n1",
    "tee /dev/disk4 < x.img",
])
def test_writing_data_to_a_disk_asks(command):
    assert detect_hardline_command(command)[0] is False
    assert detect_dangerous_command(command)[0] is True


def test_flashing_a_card_keeps_its_saved_approval_and_yolo(person, monkeypatch):
    commands = [f"dd if=x.iso of={device}" for device in ("/dev/rdisk4", "/dev/disk/by-id/usb-Card", "/dev/vg0/vm-disk")]
    gate.load_permanent({"disk copy"})
    assert all(_guard(command, person)["approved"] for command in commands)
    gate._permanent_approved.clear()
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", True)
    assert all(_guard(command, person)["approved"] for command in commands)
    person.answers.assert_not_called()


_RUN = 'wipefs -a /dev/sda'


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
