"""Binary file extensions to skip for text-based operations (ported from
free-code src/constants/files.ts)."""

# MapInfo attribute tables also use .mid, so only .midi is unconditionally binary.
MIDI_EXTENSIONS = frozenset({".mid", ".midi"})
MIDI_MAGIC = b"MThd"
MAX_MIDI_BYTES = 16 * 1024 * 1024

# Images, video, audio, archives, executables, documents (.pdf deliberately
# excluded — text-based, agents may want to inspect), fonts, bytecode/VM,
# databases, design/3D, Flash, lock/profiling data.
BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tiff", ".tif",
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".wmv", ".flv", ".m4v", ".mpeg", ".mpg",
    ".mp3", ".wav", ".ogg", ".flac", ".aac", ".m4a", ".wma", ".aiff", ".opus", ".midi",
    ".zip", ".tar", ".gz", ".bz2", ".7z", ".rar", ".xz", ".z", ".tgz", ".iso",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".obj", ".lib", ".app", ".msi", ".deb", ".rpm",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".odt", ".ods", ".odp",
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    ".pyc", ".pyo", ".class", ".jar", ".war", ".ear", ".node", ".wasm", ".rlib",
    ".sqlite", ".sqlite3", ".db", ".mdb", ".idx",
    ".psd", ".ai", ".eps", ".sketch", ".fig", ".xd", ".blend", ".3ds", ".max",
    ".swf", ".fla", ".lockb", ".dat", ".data",
})

# Container documents (OOXML/ODF/EPUB zips, OLE, RTF) a plain-text write can
# NEVER produce validly: read_file auto-extracts them, so writing the text back
# via write_file/patch silently destroys the document. PDF is deliberately
# absent — raw PDF syntax is text-authorable, so only overwrites are dangerous
# (the write guard handles that via is_pdf_path).
OPAQUE_DOCUMENT_EXTENSIONS = frozenset({
    ".doc", ".docx", ".docm", ".xls", ".xlsx", ".xlsm", ".xlsb",
    ".ppt", ".pps", ".pot", ".pptx", ".pptm", ".ppsx", ".ppsm",
    ".odt", ".ods", ".odp", ".rtf", ".epub", ".midi",
})


# SQLite journal sidecars (``x.db-wal``, ``x.sqlite3-shm``, ``x.db-journal``)
# hang their marker off the database's own extension, so the final ``.suffix``
# is ".db-wal" — never in any extension set — and both the read guard and the
# write guard would treat the raw page bytes as text.
_SQLITE_SIDECAR_MARKERS = ("-wal", "-shm", "-journal")

# Only these suffixes take a sidecar marker; ``report.docx-wal`` is not a
# document and must not be treated as one.
_SQLITE_EXTENSIONS = frozenset({".db", ".sqlite", ".sqlite3"})
assert _SQLITE_EXTENSIONS <= BINARY_EXTENSIONS


def _lower_suffix(path: str) -> str:
    """Lower-cased final ``.suffix`` of ``path`` ("" when there is no dot)."""
    dot = path.rfind(".")
    return "" if dot == -1 else path[dot:].lower()


def _strip_sidecar_marker(suffix: str) -> str | None:
    """Return the database suffix a lower-cased sidecar suffix hangs off
    (``.db-wal`` -> ``.db``), or None when ``suffix`` is not a SQLite sidecar."""
    for marker in _SQLITE_SIDECAR_MARKERS:
        if suffix.endswith(marker):
            base = suffix[: -len(marker)]
            if base in _SQLITE_EXTENSIONS:
                return base
    return None


def _has_extension_in(path: str, extensions: frozenset) -> bool:
    """Case-insensitive check on the final ``.suffix``; pure string, no I/O.
    A SQLite sidecar counts as its database's extension (only SQLite suffixes
    are stripped, so ``x.docx-wal`` stays unrecognised)."""
    suffix = _lower_suffix(path)
    return (_strip_sidecar_marker(suffix) or suffix) in extensions


# Columnar data formats. A plain-encoded string column has no NUL in its first KB, so the byte
# sniff alone serves the page bytes as "text". The extension does not decide by itself: real text
# files carry these suffixes too (a git-lfs pointer, a Csound or GStreamer ``.orc`` source).
_COLUMNAR_MAGIC: dict[str, tuple[bytes, ...]] = {
    ".parquet": (b"PAR1",), ".parq": (b"PAR1",), ".orc": (b"ORC",),
    ".feather": (b"FEA1", b"ARROW1"), ".arrow": (b"ARROW1",),
}


def is_columnar_data(path: str, sample: bytes | None) -> bool:
    """True when ``path`` has a columnar-data suffix and ``sample`` opens with that format's magic."""
    return bool(sample) and sample.startswith(_COLUMNAR_MAGIC.get(_lower_suffix(path), ()))


def _is_likely_binary_bytes(sample: bytes) -> bool:
    """Flag NULs, UTF-16 BOMs and invalid UTF-8 while tolerating a cut-off final character."""
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    # 0xFF/0xFE never occur in UTF-8, so a UTF-16 BOM is never a boundary cut
    # (a BOM-only file would otherwise read as one line of U+FFFD).
    if sample[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return True
    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError as exc:
        # UTF-8 sequences are at most 4 bytes: an error starting in the
        # last 3 bytes with a clean prefix is a boundary cut, not binary.
        if exc.start >= len(sample) - 3:
            try:
                sample[: exc.start].decode("utf-8")
                return False
            except UnicodeDecodeError:
                pass
        return True


def is_binary_sample(path: str, sample: bytes) -> bool:
    """Check the extension, columnar signature and byte content of a file sample."""
    return has_binary_extension(path) or is_columnar_data(path, sample) or _is_likely_binary_bytes(sample)


def is_sqlite_database(path: str) -> bool:
    """True for ``x.db`` / ``x.sqlite`` / ``x.sqlite3`` paths (not their sidecars).
    Pure string, no I/O."""
    return _lower_suffix(path) in _SQLITE_EXTENSIONS


def is_sqlite_sidecar(path: str) -> bool:
    """True for ``x.db-wal`` / ``x.sqlite3-shm`` / ``x.db-journal`` paths.
    Pure string, no I/O — a sidecar path is never a legitimate text target
    even when no sidecar exists on disk (a checkpointed db has none)."""
    return _strip_sidecar_marker(_lower_suffix(path)) is not None


def has_binary_extension(path: str) -> bool:
    return _has_extension_in(path, BINARY_EXTENSIONS)


def has_opaque_document_extension(path: str) -> bool:
    return _has_extension_in(path, OPAQUE_DOCUMENT_EXTENSIONS)


def is_pdf_path(path: str) -> bool:
    return path.lower().endswith(".pdf")
