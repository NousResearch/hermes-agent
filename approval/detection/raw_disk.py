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
    "mke2fs": (FORMAT_DESCRIPTION, lambda a: _on_disk(a, "bCdEefgGiIJlLmMNoOrtTUz", unless={"-n"})),
    "mkswap": (FORMAT_DESCRIPTION, lambda a: _on_disk(a, "eLoipsUv", unless={"-h"})),
    "diskutil": (FORMAT_DESCRIPTION, _diskutil),
}


def _wiped_disk(command: ShellCommand) -> tuple[str, tuple[str, ...]] | None:
    """(what happens, the disks named) when *command* erases or formats a disk."""
    name, args = command.name, command.argv[1:]
    description, writes = (FORMAT_DESCRIPTION, _newfs) if re.fullmatch(r"newfs(?:_\w+)?", name) else _WRITERS.get(name, ("", None))
    if not writes or not writes(args):
        return None
    return description, tuple(arg for arg in args if _is_disk(arg, lvm=True) or _MAC_DISK_RE.fullmatch(arg))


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
            return tuple(wiped for _, commands in read_shell(command) for wiped in map(_wiped_disk, commands) if wiped)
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
