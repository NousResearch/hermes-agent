"""Raw disk writes the text rules on the hardline floor do not name: disk erasers, macOS disks, LVM/RAID
volumes and quoted device operands.

Nothing here can be approved, so only a real write counts: a rehearsal or help run, a disk image or
loop device (files, not disks) and text that merely names a command all stay runnable.
"""

import posixpath
import re
from collections.abc import Callable, Iterator

from approval.detection.parser_budget import _scan_shell
from approval.detection.shell_commands import ShellCommand, read_shell, unquoted

WIPE_DESCRIPTION = "wipe raw block device"
_FORMAT_DESCRIPTION = "format raw block device"
_DD_DESCRIPTION = "dd to raw block device"
_REDIRECT_DESCRIPTION = "redirect to raw block device"
_COPY_DESCRIPTION = "write to block device"

_DEVICE_RE = re.compile(
    r"/dev/(?:(?:sd|hd|vd|xvd|nvme\d|mmcblk|md[\d/]|dm-|r?disk\d)[^/]*"
    r"|mapper/(?!control$|loop)[^/]+|disk/by-[a-z]+/[^/]+)")
# LVM's own spelling, /dev/<group>/<volume>; the named folders hold files, terminals and other devices.
_LVM_RE = re.compile(
    r"/dev/(?!(?:shm|fd|pts|usb|bus|char|cpu|dri|input|snd|net|serial|vfio|mqueue|hugepages|mapper|disk)/)[^/]+/[^/]+")
_MAC_DISK_RE = re.compile(r"(?:/dev/)?r?disk\d+(?:s\d+)*")
_MENTION_RE = re.compile(r"/dev/|diskutil")
_QUOTE_CHARS = str.maketrans("", "", "'\"\\")
_INFO = frozenset({"--help", "--version", "-V"})
_DISKUTIL_WRITES = frozenset({
    "erasedisk", "erasevolume", "zerodisk", "randomdisk", "secureerase", "reformat", "partitiondisk"})


def _is_disk(path: str, lvm: bool = False) -> bool:
    """With *lvm*, also /dev/<group>/<volume>: only for programs that write devices, not for `>`."""
    if not path.startswith("/"):
        return False
    path = re.sub("^//+", "/", posixpath.normpath(path))
    return bool(_DEVICE_RE.fullmatch(path) or (lvm and _LVM_RE.fullmatch(path)))


def _flags(args: list[str], valued: str) -> set[str]:
    """Long options and single letters given; a letter in *valued* owns the rest of its word."""
    flags: set[str] = set()
    for arg in args:
        if arg.startswith("--"):
            flags.add(arg.partition("=")[0])
        elif arg.startswith("-"):
            for letter in arg[1:]:
                flags.add("-" + letter)
                if letter in valued:
                    break
    return flags


def _on_disk(args: list[str], valued: str = "", needs: set[str] | None = None, unless: set[str] | None = None) -> bool:
    flags = _flags(args, valued)

    def given(names: set[str] | frozenset[str]) -> bool:  # `--no-a` is `--no-act`
        return any(name == flag or (len(flag) > 2 and name.startswith(flag)) for flag in flags for name in names)

    written = [arg for before, arg in zip(["", *args], args) if before != "--random-source"]  # shred only reads that one
    return (any(_is_disk(arg, lvm=True) for arg in written) and not given(_INFO | (unless or set()))
            and (needs is None or given(needs)))


def _newfs(args: list[str]) -> bool:
    return _on_disk(args, unless={"-N"})


def _diskutil(args: list[str]) -> bool:
    verbs = [arg.lower() for arg in args if arg.lower() != "quiet"][:1]
    return bool(verbs and verbs[0] in _DISKUTIL_WRITES) and any(_MAC_DISK_RE.fullmatch(arg) for arg in args)


# program -> (what the refusal says, whether these arguments write to a disk)
_WRITERS: dict[str, tuple[str, Callable[[list[str]], bool]]] = {
    "wipefs": (WIPE_DESCRIPTION, lambda a: _on_disk(a, "oOt", {"-a", "--all"}, {"-n", "--no-act", "-h"})),
    "sgdisk": (WIPE_DESCRIPTION, lambda a: _on_disk(
        a, "aAbcCdijklmnNrRStTuU", {"-z", "-Z", "-o", "--zap", "--zap-all", "--clear"}, {"-P", "--pretend"})),
    "blkdiscard": (WIPE_DESCRIPTION, lambda a: _on_disk(a, "olp", unless={"-h"})),
    "shred": (WIPE_DESCRIPTION, lambda a: _on_disk(a, "ns")),
    "mke2fs": (_FORMAT_DESCRIPTION, lambda a: _on_disk(a, "bCdEefgGiIJlLmMNoOrtTUz", unless={"-n"})),
    "mkswap": (_FORMAT_DESCRIPTION, lambda a: _on_disk(a, "eLoipsUv", unless={"-h"})),
    "diskutil": (_FORMAT_DESCRIPTION, _diskutil),
    "dd": (_DD_DESCRIPTION, lambda a: any(arg.startswith("of=") and _is_disk(arg[3:], lvm=True) for arg in a)),
}


def _written_disk(command: ShellCommand) -> str | None:
    name, args = command.name, command.argv[1:]
    if re.fullmatch(r"newfs(?:_\w+)?", name):
        return _FORMAT_DESCRIPTION if _newfs(args) else None
    description, writes = _WRITERS.get(name, ("", None))
    return description if writes and writes(args) else None


def _redirects_to_disk(text: str) -> bool:
    """An unquoted, unescaped `>` whose operand, quoted or not, is a disk."""
    from approval.detection.patterns import _read_shell_word

    for kind, i, j, quote in _scan_shell(text, subst="q", comments=True):
        if kind == "char" and quote is None and text[i] == ">" and text[j:j + 1] not in (">", "("):
            start, end, _ = _read_shell_word(text, j + (text[j:j + 1] in ("|", "&")))
            if _is_disk(unquoted(text[start:end])):
                return True
    return False


def _names_a_disk(command: str) -> bool:
    return bool(_MENTION_RE.search(command.translate(_QUOTE_CHARS)))


def raw_disk_write(command: str) -> str | None:
    """The hardline description when *command* destroys a disk's contents on this machine."""
    if not _names_a_disk(command):
        return None
    for text, commands in read_shell(command):
        if finding := next(filter(None, map(_written_disk, commands)), None):
            return finding
        if ">" in text and _redirects_to_disk(text):
            return _REDIRECT_DESCRIPTION
    return None


def disk_copy_findings(command: str) -> Iterator[str]:
    """`tee`/`cp`/`mv`/`install` onto a disk: a prompt, as those tools already get for /dev/sd*."""
    if not _names_a_disk(command):
        return
    for _, commands in read_shell(command):
        for launched in commands:
            operands = [arg for arg in launched.argv[1:] if not arg.startswith("-")]
            targets = operands if launched.name == "tee" else operands[-1:] if launched.name in ("cp", "mv", "install") else []
            if any(map(_is_disk, targets)):
                yield _COPY_DESCRIPTION
