"""Raw disk writes the text rules do not name: disk erasers, macOS disks, LVM/RAID volumes and quoted
device operands.

A tool that only erases or formats is refused and cannot be approved, so only a real write counts: a
rehearsal or help run, a disk image or loop device (files, not disks) and text that merely names a
command all stay runnable. Writing data to a disk (`dd`, `>`, `cp`, `tee`) is also how people flash an SD
card or restore a backup, so it asks; the plain /dev/sd* spellings stay refused by the text rules.
"""

import posixpath
import re
from collections.abc import Callable, Iterator

from approval.detection.parser_budget import _scan_shell
from approval.detection.shell_commands import ShellCommand, read_shell, unquoted

WIPE_DESCRIPTION = "wipe raw block device"
_FORMAT_DESCRIPTION = "format raw block device"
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
    """With *lvm*, also /dev/<group>/<volume>: only for tools that erase or format, since tapes and
    virtio ports share that shape."""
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
    """The hardline description when *command* erases or formats a disk on this machine."""
    if not _names_a_disk(command):
        return None
    for _, commands in read_shell(command):
        if finding := next(filter(None, map(_written_disk, commands)), None):
            return finding
    return None


def _copy_targets(command: ShellCommand) -> list[str]:
    """The paths a data-writing tool writes to."""
    name, args = command.name, command.argv[1:]
    if name == "dd":
        return [arg[3:] for arg in args if arg.startswith("of=")]
    operands = [arg for arg in args if not arg.startswith("-")]
    if name == "tee":
        return operands
    if name not in ("cp", "mv", "install"):
        return []
    options = args[:args.index("--")] if "--" in args else args
    # `-t DIR` / `--target-directory=DIR` (or any prefix) names a folder, so every operand is only read.
    into_folder = any(flag == "-t" or flag.startswith("--t") for flag in _flags(options, "gmoSt"))
    return [] if into_folder else operands[-1:]


def disk_copy_findings(command: str) -> Iterator[str]:
    """`dd`, `>`, `tee`, `cp`, `mv` or `install` onto a disk: a prompt, as for /dev/sd*."""
    if not _names_a_disk(command):
        return
    for text, commands in read_shell(command):
        if any(_is_disk(target) for launched in commands for target in _copy_targets(launched)) or (
                ">" in text and _redirects_to_disk(text)):
            yield _COPY_DESCRIPTION
