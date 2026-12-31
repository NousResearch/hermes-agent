"""Raw disk writes the text rules do not name: disk erasers, macOS disks, LVM/RAID volumes and quoted
device operands.

A tool that only erases or formats needs a person's answer every time, also under YOLO, and is refused
where nobody can answer. So only a real write counts: a rehearsal or help run, a disk image or loop device
(files, not disks) and text that merely names a command all stay runnable. `mkfs`, and `dd` or `>` onto
/dev/sda and the like, follow the same rule through the text rules in `patterns.DISK_WIPE_PATTERNS`. Any
other data written to a disk (`dd`, `>`, `cp`, `tee`) is also how people flash an SD card or restore a
backup, so it is an ordinary prompt.
"""

import posixpath
import re
import shlex
from collections.abc import Callable, Iterator

from approval.detection.git_programs import with_git_programs
from approval.detection.parser_budget import DiskWipes, ParserBudgetExceeded, _scan_shell, parser_budget
from approval.detection.shell_commands import ShellCommand, read_shell, unquoted

WIPE_DESCRIPTION = "wipe raw block device"
FORMAT_DESCRIPTION = "format raw block device"
# Never saved, never answered by YOLO, the allowlist or the smart reviewer (approval/gate.py).
DISK_WIPE_DESCRIPTIONS = frozenset({WIPE_DESCRIPTION, FORMAT_DESCRIPTION})
_COPY_DESCRIPTION = "write to block device"

_DEVICE_RE = re.compile(
    r"/dev/(?:(?:sd|hd|vd|xvd|nvme\d|mmcblk|md[\d/]|dm-|r?disk\d)[^/]*"
    r"|mapper/(?!control$|loop)[^/]+|disk/by-[a-z]+/[^/]+)")
# LVM's own spelling, /dev/<group>/<volume>; the named folders hold files, terminals and other devices.
_LVM_RE = re.compile(
    r"/dev/(?!(?:shm|fd|pts|usb|bus|char|cpu|dri|input|snd|net|serial|vfio|mqueue|hugepages|mapper|disk"
    r"|rmt|virtio-ports|infiniband|nvidia-caps|bsg|dvb)/)[^/]+/[^/]+")
_MAC_DISK_RE = re.compile(r"(?:/dev/)?r?disk\d+(?:s\d+)*")
_MENTION_RE = re.compile(r"/dev/|diskutil")
_WIPE_TOOL_RE = re.compile(r"wipefs|sgdisk|blkdiscard|shred|mke2fs|mkswap|newfs|diskutil", re.IGNORECASE)
_WRITTEN_DEVICE_RE = re.compile(r"(?:of=|>\s*)(/dev/\w+)", re.IGNORECASE)
_SIZE_RE = re.compile(r"\d+[skmgt]?", re.IGNORECASE)
_OPERATORS = ";|&<>()`\n"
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


def _read_args(args: list[str], valued: str) -> tuple[set[str], list[str]]:
    """(options given, operands). *valued* names the options that take a value, letters first, then long ones:
    `oOt offset output types`. The value is the rest of the word or the next argument, and is neither."""
    letters, *long_names = valued.split(" ")
    flags: set[str] = set()
    operands: list[str] = []
    rest = iter(args)
    for arg in rest:
        if arg == "--":
            operands += rest
        elif arg.startswith("--"):
            name, has_value, _ = arg.partition("=")
            flags.add(name)
            if not has_value and any(long.startswith(name[2:]) for long in long_names):
                next(rest, None)
        elif arg.startswith("-") and arg != "-":
            for index, letter in enumerate(arg[1:], 2):
                flags.add("-" + letter)
                if letter in letters:
                    if index == len(arg):
                        next(rest, None)
                    break
        else:
            operands.append(arg)
    return flags, operands


def _on_disk(args: list[str], valued: str = "", needs: set[str] | None = None, unless: set[str] | None = None) -> list[str]:
    """The disks among the operands, when the options given make the program write to them."""
    flags, operands = _read_args(args, valued)

    def given(names: set[str] | frozenset[str]) -> bool:  # `--no-a` is `--no-act`
        return any(name == flag or (len(flag) > 2 and name.startswith(flag)) for flag in flags for name in names)

    if given(_INFO | (unless or set())) or not (needs is None or given(needs)):
        return []
    return [arg for arg in operands if _is_disk(arg, lvm=True)]


def _diskutil(args: list[str]) -> list[str]:
    verbs = [arg.lower() for arg in args if arg.lower() != "quiet"][:1]
    return [arg for arg in args if _MAC_DISK_RE.fullmatch(arg)] if verbs and verbs[0] in _DISKUTIL_WRITES else []


# The `newfs` tools share the rehearsal option -N, but not the letters that take a value.
_NEWFS_VALUED = {"newfs": "LOSTabcdefghikmoprs", "newfs_hfs": "UGMbciDnv", "newfs_msdos": "BFIOSabcefhikmnorsuv",
                 "newfs_exfat": "ISabcnsv"}
# program -> (what the refusal says, the disks these arguments write to)
_WRITERS: dict[str, tuple[str, Callable[[list[str]], list[str]]]] = {
    "wipefs": (WIPE_DESCRIPTION, lambda a: _on_disk(
        a, "oOt offset output types", {"-a", "--all"}, {"-n", "--no-act", "-h"})),
    "sgdisk": (WIPE_DESCRIPTION, lambda a: _on_disk(
        a, "aAbBcdhijklmnNrRStTuU set-alignment attributes backup byte-swap-name change-name delete hybrid info"
        " move-main-table move-backup-table load-backup gpttombr new largest-new transpose replicate resize-table"
        " typecode transform-bsd partition-guid disk-guid",
        {"-z", "-Z", "-o", "--zap", "--zap-all", "--clear"}, {"-P", "--pretend"})),
    "blkdiscard": (WIPE_DESCRIPTION, lambda a: _on_disk(a, "olp offset length step", unless={"-h"})),
    "shred": (WIPE_DESCRIPTION, lambda a: _on_disk(a, "ns iterations size random-source")),
    "mke2fs": (FORMAT_DESCRIPTION, lambda a: _on_disk(a, "bCdEefgGiIJlLmMNoOrRstTUz", unless={"-n"})),
    "mkswap": (FORMAT_DESCRIPTION, lambda a: _on_disk(
        a, "eLopsUv endianness label offset pagesize size uuid swapversion", unless={"-h"})),
    "diskutil": (FORMAT_DESCRIPTION, _diskutil),
    **{name: (FORMAT_DESCRIPTION, lambda a, valued=valued: _on_disk(a, valued, unless={"-N"}))
       for name, valued in _NEWFS_VALUED.items()},
}


def _wiped_disk(command: ShellCommand) -> tuple[str, tuple[str, ...]] | None:
    """(what happens, the disks named) when *command* erases or formats a disk."""
    name = "newfs_exfat" if re.fullmatch(r"newfs_(?!hfs|msdos)\w+", command.name) else command.name
    description, disks_written = _WRITERS.get(name, ("", None))
    disks = disks_written(command.argv[1:]) if disks_written else []
    return (description, tuple(disks)) if disks else None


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


def tool_wipes(command: str) -> DiskWipes:
    """``(approval key, disks)`` for each program in *command* that erases or formats a disk on this machine.
    A command that names such a tool and a disk but is too complex to read counts as one."""
    if not _names_a_disk(command) or not _WIPE_TOOL_RE.search(command.translate(_QUOTE_CHARS)):
        return ()
    try:
        with parser_budget(command):
            return tuple(wiped for part in with_git_programs(command) for _, commands in read_shell(part)
                         for wiped in map(_wiped_disk, commands) if wiped)
    except (ParserBudgetExceeded, RecursionError):
        return ((WIPE_DESCRIPTION, ("command too complex to tell which disk",)),)


def _operands(text: str) -> list[str]:
    """The arguments that are not options, up to the end of the command *text* starts in."""
    lexer = shlex.shlex(text, posix=True, punctuation_chars=_OPERATORS)
    lexer.whitespace, lexer.whitespace_split, lexer.commenters = " \t\r", True, ""
    words: list[str] = []
    try:
        for word in lexer:
            if word.startswith("#") or word and not word.strip(_OPERATORS):
                break
            words.append(word)
    except ValueError:  # *text* starts inside a quoted payload, whose closing quote is unpaired here
        words = [word.strip("'\"") for word in re.split(f"[{_OPERATORS}]", text, maxsplit=1)[0].split()]
    return [word for word in words if word and not word.startswith("-")]


def text_rule_wipe(key: str, rule: re.Pattern, text: str) -> tuple[str, tuple[str, ...]]:
    """``(key, disks)`` for a `DISK_WIPE_PATTERNS` *rule* that matches *text*. The rules ignore case, so *text*
    is not lowercased: that would change the names, and the length of a text with `İ`."""
    disks: list[str] = []
    for found in rule.finditer(text):
        if key == FORMAT_DESCRIPTION:  # the rule ends at the program name, its operands follow
            operands = _operands(text[found.end():])
            files = [word for word in operands if not _SIZE_RE.fullmatch(word)] or operands  # `disk.img 4096`: a block count
            disks += [word.split()[0] for word in operands if word.startswith("/dev/")] or files[-1:]
        else:
            disks += _WRITTEN_DEVICE_RE.findall(found[0])
    return key, tuple(disks) or ("no disk named",)


def _copy_targets(command: ShellCommand) -> list[str]:
    """The paths a data-writing tool writes to."""
    name, args = command.name, command.argv[1:]
    if name == "dd":
        return [arg[3:] for arg in args if arg.startswith("of=")]
    if name == "tee":
        return [arg for arg in args if not arg.startswith("-")]
    if name not in ("cp", "mv", "install"):
        return []
    flags, operands = _read_args(
        args, "gmoSt target-directory suffix no-preserve sparse group mode owner strip-program")
    # `-t DIR` / `--target-directory=DIR` (or any prefix) names a folder, so every operand is only read.
    into_folder = any(flag == "-t" or flag.startswith("--t") for flag in flags)
    return [] if into_folder else operands[-1:]


def disk_copy_findings(command: str) -> Iterator[str]:
    """`dd`, `>`, `tee`, `cp`, `mv` or `install` onto a disk: a prompt, as for /dev/sd*."""
    if not _names_a_disk(command):
        return
    for text, commands in read_shell(command):
        if any(_is_disk(target) for launched in commands for target in _copy_targets(launched)) or (
                ">" in text and _redirects_to_disk(text)):
            yield _COPY_DESCRIPTION
