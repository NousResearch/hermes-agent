"""Binary file extensions to skip for text-based operations (ported from
free-code src/constants/files.ts)."""

# Images, video, audio, archives, executables, documents (.pdf deliberately
# excluded — text-based, agents may want to inspect), fonts, bytecode/VM,
# databases, design/3D, Flash, lock/profiling data.
BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tiff", ".tif",
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".wmv", ".flv", ".m4v", ".mpeg", ".mpg",
    ".mp3", ".wav", ".ogg", ".flac", ".aac", ".m4a", ".wma", ".aiff", ".opus",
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
    ".odt", ".ods", ".odp", ".rtf", ".epub",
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


# --- Binary-content identification -------------------------------------------

_MAGIC_SIGNATURES: tuple = (
    # (prefix bytes, human name) — ordered, first match wins. Longest
    # prefixes for a shared first byte come first.
    (b"\x89PNG\r\n\x1a\n", "PNG image data"),
    (b"\xff\xd8\xff", "JPEG image data"),
    (b"GIF87a", "GIF image data"),
    (b"GIF89a", "GIF image data"),
    (b"RIFF", "RIFF container (WAV/AVI/WebP family)"),
    (b"%PDF-", "PDF document"),
    (b"PK\x03\x04", "ZIP archive (also docx/xlsx/jar/apk)"),
    (b"PK\x05\x06", "ZIP archive (empty)"),
    (b"\x1f\x8b", "gzip compressed data"),
    (b"BZh", "bzip2 compressed data"),
    (b"\xfd7zXZ\x00", "xz compressed data"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip archive"),
    (b"\x7fELF", "ELF executable"),
    (b"MZ", "Windows PE executable"),
    (b"\xcf\xfa\xed\xfe", "Mach-O executable (64-bit)"),
    (b"\xca\xfe\xba\xbe", "Mach-O universal binary / Java class"),
    (b"SQLite format 3\x00", "SQLite database"),
    (b"OggS", "Ogg container"),
    (b"fLaC", "FLAC audio"),
    (b"ID3", "MP3 audio (ID3 tag)"),
    (b"\x00\x00\x00", "ISO media container (MP4/MOV family)"),  # ftyp at +4
    (b"BM", "BMP image data"),
    (b"PAR1", "Parquet data"),
    (b"FEA1", "Feather data"),
    (b"ARROW1", "Arrow data"),
    (b"ORC", "ORC data"),
    (b"II*\x00", "TIFF image data (little-endian)"),
    (b"MM\x00*", "TIFF image data (big-endian)"),
)


def identify_binary_bytes(sample: bytes) -> str:
    """Best-effort human name for binary content from its magic bytes; never raises.
    The ISO-media entry additionally requires ``ftyp`` at offset 4 (three leading
    NULs alone are too weak a signature)."""
    for prefix, name in _MAGIC_SIGNATURES:
        if sample.startswith(prefix):
            if name.startswith("ISO media") and sample[4:8] != b"ftyp":
                continue
            return name
    return "unknown binary"


def describe_binary_file(sample: bytes | None, file_size: int) -> str:
    """One-line binary-file refusal naming the TYPE ("PNG image data, 4.1 KB"), so the
    model gets what-is-this in one read instead of hunting for tools it may lack."""
    kind = identify_binary_bytes(sample or b"")
    if file_size >= 1024 * 1024:
        size = f"{file_size / (1024 * 1024):.1f} MB"
    elif file_size >= 1024:
        size = f"{file_size / 1024:.1f} KB"
    else:
        size = f"{file_size} bytes"
    return f"Binary file ({kind}, {size}) — cannot display as text."
