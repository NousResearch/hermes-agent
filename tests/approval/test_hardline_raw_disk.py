"""Tools that erase a disk ask a person every time; writing data to a disk is an ordinary prompt.

Commands here are only classified, never run.
"""

import threading
from unittest.mock import MagicMock

import pytest

from approval import context as approval_context
from approval import gate
from approval import smart as approval_smart
from approval.detection.raw_disk import DISK_WIPE_DESCRIPTIONS
from approval.gate import check_all_command_guards, detect_dangerous_command, detect_hardline_command
from hermes_cli.approvals_test import evaluate_command

SESSION = "disk-wipe"
WIPE = "wipefs -a /dev/sdb"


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
])
def test_erasing_a_disk_asks_even_under_yolo(command, person, monkeypatch):
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", True)
    assert _guard(command, person)["user_approved"] is True
    person.answers.assert_called_once()
    assert person.answers.call_args.args[0] == command
    assert detect_dangerous_command(command)[1] in DISK_WIPE_DESCRIPTIONS


@pytest.mark.parametrize("bypass", ["manual", "off", "yolo", "session yolo", "allowlist", "smart"])
def test_only_a_person_approves_a_wipe_one_run_at_a_time(bypass, person, monkeypatch):
    guardian = MagicMock(return_value="approve")
    monkeypatch.setattr(approval_smart, "_smart_approve", guardian)
    if bypass in ("manual", "off", "smart"):
        person(bypass)
    elif bypass == "yolo":
        monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", True)
    elif bypass == "session yolo":
        gate.enable_session_yolo(SESSION)
    else:
        gate.load_permanent({WIPE, "wipefs *", *DISK_WIPE_DESCRIPTIONS})
    person.answers.return_value = "always"  # an old client that still offers it
    for _ in range(2):
        assert _guard(WIPE, person)["approved"] is True
    assert person.answers.call_count == 2
    command, description = person.answers.call_args.args[:2]
    assert command == WIPE and "/dev/sdb" in description
    assert person.answers.call_args.kwargs["allow_session"] is False
    assert person.answers.call_args.kwargs["allow_permanent"] is False
    person.answers.return_value = "deny"
    assert _guard(WIPE, person)["approved"] is False
    guardian.assert_not_called()
    assert evaluate_command(WIPE)["verdict"] == "ask-approval"


def test_a_chat_card_shows_the_command_and_disk_and_offers_once_or_deny(person, monkeypatch):
    gate.enable_session_yolo(SESSION)
    monkeypatch.delenv("HERMES_INTERACTIVE")
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    cards = []

    def notify(card):
        cards.append(card)
        threading.Thread(target=gate.resolve_gateway_approval, args=(SESSION, "session")).start()
    gate.register_gateway_notify(SESSION, notify)
    try:
        assert check_all_command_guards(WIPE, "local")["approved"] is True
        assert check_all_command_guards(WIPE, "local")["approved"] is True
    finally:
        gate.unregister_gateway_notify(SESSION)
    assert len(cards) == 2  # a "session" answer covered one run
    assert cards[0]["command"] == WIPE and "/dev/sdb" in cards[0]["description"]
    assert cards[0]["allow_session"] is False and cards[0]["allow_permanent"] is False


@pytest.mark.parametrize("marker", ["HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", None])
@pytest.mark.parametrize("bypass", ["approve", "yolo"])
def test_a_wipe_is_refused_where_nobody_can_answer(marker, bypass, person, monkeypatch):
    monkeypatch.delenv("HERMES_INTERACTIVE")
    if marker:
        monkeypatch.setenv(marker, "1")
    if bypass == "yolo":
        monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", True)
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "approve")
    monkeypatch.setattr(approval_context, "_get_single_query_approval_mode", lambda: "approve")
    gate.load_permanent({WIPE, *DISK_WIPE_DESCRIPTIONS})
    refused = _guard(WIPE, person)
    assert refused["approved"] is False
    assert "no human is present" in refused["message"] and "interactive chat" in refused["message"]
    person.answers.assert_not_called()
    assert _guard("rm -rf build", person)["approved"] is True


def test_an_automatic_answerer_is_not_a_person(person):
    person.answers = lambda *_a, **_k: "once"
    person.answers._is_auto_approve = True
    assert _guard(WIPE, person)["approved"] is False


@pytest.mark.parametrize("command", [
    "adb shell recovery --wipe_data",
    "adb shell wipefs /dev/block/sda",
    "adb shell wipefs -a /dev/block/sda",
    "fastboot erase userdata",
    "fastboot -w",
    "ssh host 'wipefs -a /dev/sdb'",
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


@pytest.mark.parametrize("command", ["mkfs.ext4 /dev/sdb1", "dd if=x.iso of=/dev/sda", "cat x > /dev/nvme0n1"])
def test_the_blocklist_still_refuses(command, person):
    assert _guard(command, person)["hardline"] is True
    person.answers.assert_not_called()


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
