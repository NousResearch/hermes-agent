"""Tools that erase a disk are refused outright; writing data to a disk asks.

Commands here are only classified, never run.
"""

import pytest

from approval.gate import detect_dangerous_command, detect_hardline_command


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
    "dd if=x.iso of=/dev/sda",
    "cat x > /dev/nvme0n1",
])
def test_erasing_a_disk_is_refused(command):
    assert detect_hardline_command(command)[0] is True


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


def test_a_saved_disk_copy_approval_still_covers_flashing_a_card():
    for device in ("/dev/rdisk4", "/dev/disk/by-id/usb-Card", "/dev/vg0/vm-disk"):
        assert detect_dangerous_command(f"dd if=x.iso of={device}")[1] == "disk copy"
