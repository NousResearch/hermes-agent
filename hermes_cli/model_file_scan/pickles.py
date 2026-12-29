"""Pickle-based checkpoints (.bin, .pt, .pth, .ckpt, .pkl): which Python names would loading import?

Loading a pickle runs code. This walks the opcodes with ``pickletools``, which only decodes them, and
never calls ``pickle.load`` or ``torch.load``.
"""

from __future__ import annotations

import io
import pickletools
import zipfile
import zlib
from pathlib import Path
from typing import BinaryIO

from hermes_cli.model_file_scan.findings import FileScan, Severity, printable

_MAX_PICKLE = 64 << 20
_MAX_STACKED = 16
_MAX_MEMBERS = 8          # torch.save writes one pickle per archive
_MAX_OPS = 2_000_000      # per pickle; a large real checkpoint needs well under a million
# A pre-1.6 torch.save file opens with this pickled number; four more pickles follow, then raw storage.
_TORCH_LEGACY_MAGIC = b"\x80\x02\x8a\nl\xfc\x9cF\xf9 j\xa8P\x19."
_TORCH_LEGACY_PICKLES = 5
_ZIP_MAGIC = b"PK\x03\x04"

_DANGEROUS_MODULES = frozenset({
    "os", "posix", "nt", "subprocess", "sys", "shutil", "socket", "ctypes", "importlib", "runpy",
    "pty", "commands", "webbrowser", "urllib", "requests", "http", "ftplib", "pip", "code", "codeop",
    "marshal", "types", "pickle", "_pickle", "multiprocessing", "asyncio", "bdb", "pdb", "timeit",
    "trace", "cProfile", "profile", "pydoc", "operator", "_operator", "signal", "zipimport", "pkgutil",
})
_BUILTIN_MODULES = frozenset({"builtins", "__builtin__", "__builtins__"})
_SAFE_BUILTINS = frozenset({
    "set", "frozenset", "dict", "list", "tuple", "int", "float", "bool", "str", "bytes", "bytearray",
    "complex", "slice", "range", "object",
})
_SAFE_NAMES = frozenset({
    "collections.OrderedDict", "collections.defaultdict", "collections.Counter", "collections.deque",
    "_codecs.encode", "argparse.Namespace", "copyreg._reconstructor", "copy_reg._reconstructor",
    "torch.Size", "torch.Tensor", "torch.device", "torch.dtype", "torch.nn.parameter.Parameter",
    "torch._utils._rebuild_tensor", "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_tensor_v3",
    "torch._utils._rebuild_parameter", "torch._utils._rebuild_parameter_with_state",
    "torch._utils._rebuild_qtensor", "torch._utils._rebuild_sparse_tensor",
    "torch._utils._rebuild_meta_tensor_no_storage", "torch._tensor._rebuild_from_type_v2",
    "torch.serialization._get_layout", "torch.storage.UntypedStorage", "torch.storage.TypedStorage",
    "numpy.dtype", "numpy.ndarray", "numpy.core.multiarray._reconstruct", "numpy.core.multiarray.scalar",
    "numpy._core.multiarray._reconstruct", "numpy._core.multiarray.scalar",
    "numpy.core.numeric._frombuffer", "numpy._core.numeric._frombuffer",
})
_TORCH_VALUES = frozenset({
    "float16", "float32", "float64", "bfloat16", "half", "float", "double", "int8", "int16", "int32",
    "int64", "uint8", "uint16", "uint32", "uint64", "bool", "complex64", "complex128", "qint8", "quint8",
    "qint32", "per_tensor_affine", "per_channel_affine", "strided", "sparse_coo",
})


def _classify(name: str) -> Severity | None:
    """None for a name ordinary checkpoints use."""
    module, _, attr = name.partition(" ")
    dotted = f"{module}.{attr}"
    if module in _BUILTIN_MODULES:
        return None if attr in _SAFE_BUILTINS else Severity.DANGER
    if dotted in _SAFE_NAMES or (module == "torch" and (attr in _TORCH_VALUES or attr.endswith("Storage"))):
        return None
    # Protocol 4 resolves dots in the name too: "torch.serialization" + "os.system" reaches os.system.
    # torch.storage._load_from_bytes hands its argument to torch.load, a pickle inside the pickle.
    if (module.split(".", 1)[0] in _DANGEROUS_MODULES or dotted == "torch.storage._load_from_bytes"
            or _DANGEROUS_MODULES.intersection(attr.split(".")[:-1])):
        return Severity.DANGER
    return Severity.WARNING


class _Names:
    """Follows just enough of the pickle machine to name what each import opcode imports."""

    def __init__(self):
        self.found: list[str] = []
        self.unresolved = 0
        self._recent: list[str | None] = []   # last pushed values; None for anything but a string
        self._memo: dict[int, str | None] = {}

    def next_pickle(self) -> None:
        """Each stacked pickle starts with an empty stack and memo."""
        self._recent, self._memo = [], {}

    def _push(self, value: str | None) -> None:
        self._recent = [*self._recent[-7:], value]

    def feed(self, op: str, arg: object) -> None:
        if op in ("GLOBAL", "INST"):
            self.found.append(str(arg))
            self._push(None)
        elif op == "STACK_GLOBAL":
            pair = self._recent[-2:]
            if len(pair) == 2 and None not in pair:
                self.found.append(f"{pair[0]} {pair[1]}")
            else:
                self.unresolved += 1
            self._recent = [*self._recent[:-2], None]
        elif op in ("EXT1", "EXT2", "EXT4"):
            self.unresolved += 1
            self._push(None)
        elif op == "MEMOIZE":
            self._memo[len(self._memo)] = self._recent[-1] if self._recent else None
        elif op in ("PUT", "BINPUT", "LONG_BINPUT"):
            self._memo[int(str(arg))] = self._recent[-1] if self._recent else None
        elif op in ("GET", "BINGET", "LONG_BINGET"):
            self._push(self._memo.get(int(str(arg))))
        elif op not in ("PROTO", "FRAME", "STOP"):
            self._push(arg if isinstance(arg, str) else None)


def _walk(names: _Names, stream: BinaryIO) -> bool:
    """Feed one pickle's opcodes to ``names``; False when it breaks off, or runs on past any real one."""
    try:
        for count, (op, arg, _pos) in enumerate(pickletools.genops(stream)):
            if count >= _MAX_OPS:
                return False
            names.feed(op.name, arg)
    except (ValueError, IndexError, OverflowError, UnicodeError):
        return False
    return True


def _report(scan: FileScan, names: _Names, where: str) -> None:
    for name in dict.fromkeys(names.found):
        severity = _classify(name)
        if severity is None:
            continue
        shown = printable(name.replace(" ", ".", 1), 100)
        message = (f"{where} would run code when loaded: it imports {shown}" if severity is Severity.DANGER
                   else f"{where} imports {shown}, which ordinary checkpoints do not need")
        scan.add(severity, "pickle-import", message)
    if names.unresolved:
        scan.add(Severity.WARNING, "pickle-import", f"{where} hides the name of something it imports")


def _scan_stream(scan: FileScan, data: bytes, where: str, *, complete: bool) -> None:
    stream, names, pickles = io.BytesIO(data), _Names(), 0
    limit = _TORCH_LEGACY_PICKLES if data.startswith(_TORCH_LEGACY_MAGIC) else _MAX_STACKED
    while pickles < limit and stream.tell() < len(data):
        names.next_pickle()
        if not _walk(names, stream):
            break
        pickles += 1
    _report(scan, names, where)
    # Code in a pickle runs as it is read, so a broken tail does not make the part before it harmless.
    if pickles == 0:
        scan.add(Severity.WARNING, "malformed", f"{where} starts like a pickle but cannot be decoded to its end")
        scan.skipped.append(f"{where} after the part that could be decoded")
    if not complete:
        scan.skipped.append(f"{where} beyond its first {_MAX_PICKLE >> 20} MB")


def _scan_member(scan: FileScan, zf: zipfile.ZipFile, member: zipfile.ZipInfo) -> None:
    where = printable(member.filename, 80)
    try:
        with zf.open(member) as f:
            data = f.read(_MAX_PICKLE + 1)
    except (zipfile.BadZipFile, zlib.error, NotImplementedError, RuntimeError, EOFError, OSError) as exc:
        scan.add(Severity.WARNING, "malformed",
                 f"{where} cannot be read ({printable(str(exc), 80)}); PyTorch may still load it")
        scan.skipped.append(f"the contents of {where}")
        return
    _scan_stream(scan, data[:_MAX_PICKLE], where, complete=len(data) <= _MAX_PICKLE)


def _scan_zip(scan: FileScan, path: Path) -> None:
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, NotImplementedError, ValueError) as exc:
        scan.add(Severity.WARNING, "malformed", f"the archive cannot be opened ({printable(str(exc), 80)})")
        scan.skipped.append("pickle contents: the archive cannot be opened")
        return
    with zf:
        members = zf.infolist()
        pickles = [m for m in members if m.filename.lower().endswith((".pkl", ".pickle"))]
        for member in pickles[:_MAX_MEMBERS]:
            _scan_member(scan, zf, member)
    if len(pickles) > _MAX_MEMBERS:
        scan.add(Severity.WARNING, "malformed", f"the archive holds {len(pickles):,} pickles; checkpoints hold one")
        scan.skipped.append(f"all but the first {_MAX_MEMBERS} pickles in the archive")
    if code := next((m.filename for m in members if m.filename.lower().endswith(".py")), None):
        scan.add(Severity.WARNING, "custom-code",
                 "the archive carries program code (TorchScript) that runs with the model", printable(code))
    if not pickles:
        scan.skipped.append("pickle contents: the archive holds no .pkl member")


def scan_checkpoint(path: Path) -> FileScan:
    scan = FileScan(path)
    with open(path, "rb") as f:
        data = f.read(4)
        if data != _ZIP_MAGIC:
            data += f.read(_MAX_PICKLE - len(data) + 1)
    if data == _ZIP_MAGIC:
        _scan_zip(scan, path)
    elif data[:1] == b"\x80" or path.suffix.lower() in (".pkl", ".pickle"):
        _scan_stream(scan, data[:_MAX_PICKLE], "the file", complete=len(data) <= _MAX_PICKLE)
    else:
        # Protocol 0 pickles have no signature; anything they import still shows as an opcode.
        names = _Names()
        _walk(names, io.BytesIO(data[:_MAX_PICKLE]))
        if any(_classify(n) is not None for n in names.found):
            _report(scan, names, "the file")
        else:
            scan.skipped.append("pickle contents: not a format this scan recognises")
    return scan
