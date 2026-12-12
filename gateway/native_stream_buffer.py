"""Optional Rust-backed storage for high-frequency streamed text.

The gateway remains fully functional without the native library. A built
library is discovered from the checkout's ``native/rust_stream_buffer`` target.
Python remains the default fallback and retains ownership of delivery policy and
rendering.
"""

from __future__ import annotations

import ctypes
import logging
import platform
from functools import lru_cache
from pathlib import Path
from typing import Optional

from hermes_cli._startup_fast import project_root_str

logger = logging.getLogger("gateway.native_stream_buffer")


class _RustApi:
    """Typed view of the deliberately small Rust C ABI."""

    def __init__(self, library: ctypes.CDLL) -> None:
        self.library = library
        self.new = library.hermes_stream_buffer_new
        self.new.argtypes = []
        self.new.restype = ctypes.c_void_p
        self.free = library.hermes_stream_buffer_free
        self.free.argtypes = [ctypes.c_void_p]
        self.free.restype = None
        self.append = library.hermes_stream_buffer_append
        self.append.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.append.restype = ctypes.c_int
        self.set_active = library.hermes_stream_buffer_set_active
        self.set_active.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self.set_active.restype = ctypes.c_int
        self.set_ledger = library.hermes_stream_buffer_set_ledger
        self.set_ledger.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self.set_ledger.restype = ctypes.c_int
        self.clear = library.hermes_stream_buffer_clear
        self.clear.argtypes = [ctypes.c_void_p]
        self.clear.restype = None
        self.active_len = library.hermes_stream_buffer_active_len
        self.active_len.argtypes = [ctypes.c_void_p]
        self.active_len.restype = ctypes.c_size_t
        self.ledger_len = library.hermes_stream_buffer_ledger_len
        self.ledger_len.argtypes = [ctypes.c_void_p]
        self.ledger_len.restype = ctypes.c_size_t
        self.active_copy = library.hermes_stream_buffer_active_copy
        self.active_copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self.active_copy.restype = ctypes.c_size_t
        self.ledger_copy = library.hermes_stream_buffer_ledger_copy
        self.ledger_copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self.ledger_copy.restype = ctypes.c_size_t
        self.active_version = library.hermes_stream_buffer_active_version
        self.active_version.argtypes = [ctypes.c_void_p]
        self.active_version.restype = ctypes.c_uint64
        self.ledger_version = library.hermes_stream_buffer_ledger_version
        self.ledger_version.argtypes = [ctypes.c_void_p]
        self.ledger_version.restype = ctypes.c_uint64


def _library_names() -> tuple[str, ...]:
    system = platform.system().lower()
    if system == "windows":
        return ("rust_stream_buffer.dll",)
    if system == "darwin":
        return ("librust_stream_buffer.dylib", "rust_stream_buffer.dylib")
    return ("librust_stream_buffer.so", "rust_stream_buffer.so")


def _candidate_paths() -> list[Path]:
    names = _library_names()
    native_root = Path(project_root_str()) / "native" / "rust_stream_buffer" / "target"
    candidates = [
        native_root / profile / name
        for profile in ("release", "debug")
        for name in names
    ]
    return candidates


@lru_cache(maxsize=1)
def _load_rust_api() -> Optional[_RustApi]:
    for path in _candidate_paths():
        try:
            if not path.is_file():
                continue
            return _RustApi(ctypes.CDLL(str(path)))
        except (OSError, AttributeError):
            logger.debug("Rust stream buffer is not loadable from %s", path, exc_info=True)
    return None


def rust_stream_buffer_available() -> bool:
    """Return whether a compatible Rust stream buffer can be loaded."""
    return _load_rust_api() is not None


def _as_bytes(text: str) -> bytes:
    return str(text).encode("utf-8", errors="surrogatepass")


def _call_bytes(function, handle: ctypes.c_void_p, text: str, *extra: int) -> None:
    data = _as_bytes(text)
    pointer = ctypes.c_char_p(data) if data else ctypes.c_void_p()
    if not function(handle, pointer, len(data), *extra):
        raise RuntimeError("Rust stream buffer rejected a write")


class StreamBuffer:
    """Two-view accumulator with a Python fallback and optional Rust storage.

    The active view is what the gateway shows right now; the ledger is the
    complete turn. They are written independently: the ledger takes every
    delta, the active view only takes the deltas that are still on screen.

    The gateway reads a view far more often than it writes one, so reading an
    unchanged view must not copy the whole buffer out of Rust again. Each view
    carries a version counter: the copy the wrapper holds is reused until the
    version says that view moved.
    """

    __slots__ = (
        "_active_cache",
        "_active_version",
        "_api",
        "_backend",
        "_handle",
        "_ledger_cache",
        "_ledger_version",
    )

    def __init__(self, *, backend: str = "auto") -> None:
        requested = str(backend or "auto").strip().lower()
        if requested not in {"auto", "python", "rust"}:
            raise ValueError(f"unknown stream buffer backend: {backend!r}")
        api = _load_rust_api() if requested in {"auto", "rust"} else None
        if requested == "rust" and api is None:
            raise RuntimeError(
                "Rust stream buffer is unavailable; build native/rust_stream_buffer or use backend='python'"
            )
        try:
            handle = api.new() if api is not None else None
        except (OSError, RuntimeError) as exc:
            if requested == "rust":
                raise RuntimeError("Rust stream buffer could not allocate a handle") from exc
            logger.warning("Rust stream buffer constructor failed; using Python fallback")
            api = None
            handle = None
        if api is not None and handle is None:
            if requested == "rust":
                raise RuntimeError("Rust stream buffer could not allocate a handle")
            api = None
        self._backend = "rust" if api is not None else "python"
        self._api = api
        self._handle = handle if api is not None else None
        self._active_cache: Optional[str] = ""
        self._active_version: int = -1
        self._ledger_cache: Optional[str] = ""
        self._ledger_version: int = -1

    @property
    def backend(self) -> str:
        return self._backend

    def _demote_to_python(self) -> None:
        """Switch a failed optional native buffer to an equivalent Python state."""
        active = self.active()
        ledger = self.ledger()
        try:
            self.close()
        except (AttributeError, OSError, RuntimeError) as exc:
            logger.debug("Rust stream buffer release failed during fallback: %s", exc)
        self._backend = "python"
        self._api = None
        self._handle = None
        self._active_cache = active
        self._ledger_cache = ledger

    def append(self, text: str, *, active: bool = True) -> None:
        """Append to the ledger, and to the active view when ``active`` is set."""
        if not text:
            return
        api = self._api
        if api is None:
            if active:
                self._active_cache = (self._active_cache or "") + text
            self._ledger_cache = (self._ledger_cache or "") + text
            return
        handle = self._handle
        if handle is None:
            raise RuntimeError("Rust stream buffer handle is closed")
        try:
            _call_bytes(api.append, handle, text, 1 if active else 0)
        except (RuntimeError, OSError):
            if self._backend != "rust":
                raise
            self._demote_to_python()
            self.append(text, active=active)
            return
        self._active_cache = None
        self._ledger_cache = None

    def set_active(self, text: str) -> None:
        api = self._api
        if api is None:
            self._active_cache = text
            return
        handle = self._handle
        if handle is None:
            raise RuntimeError("Rust stream buffer handle is closed")
        try:
            _call_bytes(api.set_active, handle, text)
        except (RuntimeError, OSError):
            self._demote_to_python()
            self._active_cache = text
            return
        self._active_cache = None

    def set_ledger(self, text: str) -> None:
        api = self._api
        if api is None:
            self._ledger_cache = text
            return
        handle = self._handle
        if handle is None:
            raise RuntimeError("Rust stream buffer handle is closed")
        try:
            _call_bytes(api.set_ledger, handle, text)
        except (RuntimeError, OSError):
            self._demote_to_python()
            self._ledger_cache = text
            return
        self._ledger_cache = None

    def clear(self) -> None:
        if self._api is None:
            self._active_cache = ""
            self._ledger_cache = ""
            return
        try:
            self._api.clear(self._handle)
        except (RuntimeError, OSError):
            self._demote_to_python()
            self.clear()
            return
        self._active_cache = ""
        self._ledger_cache = ""

    def _read(self, length_function, copy_function) -> str:
        api = self._api
        handle = self._handle
        if api is None or handle is None:
            raise RuntimeError("Rust stream buffer handle is closed")
        length = int(length_function(handle))
        if length == 0:
            return ""
        data = ctypes.create_string_buffer(length)
        written = int(copy_function(handle, ctypes.cast(data, ctypes.c_void_p), length))
        return data.raw[: min(length, written)].decode("utf-8", errors="surrogatepass")

    def active(self) -> str:
        """The text on screen right now."""
        api = self._api
        if api is None:
            if self._active_cache is None:
                raise RuntimeError("Rust stream buffer backend is unavailable")
            return self._active_cache
        handle = self._handle
        if handle is None:
            raise RuntimeError("Rust stream buffer handle is closed")
        version = int(api.active_version(handle))
        if self._active_cache is None or self._active_version != version:
            self._active_cache = self._read(api.active_len, api.active_copy)
            self._active_version = version
        return self._active_cache

    def ledger(self) -> str:
        """The complete turn, including the text no longer on screen."""
        api = self._api
        if api is None:
            if self._ledger_cache is None:
                raise RuntimeError("Rust stream buffer backend is unavailable")
            return self._ledger_cache
        handle = self._handle
        if handle is None:
            raise RuntimeError("Rust stream buffer handle is closed")
        version = int(api.ledger_version(handle))
        if self._ledger_cache is None or self._ledger_version != version:
            self._ledger_cache = self._read(api.ledger_len, api.ledger_copy)
            self._ledger_version = version
        return self._ledger_cache

    def close(self) -> None:
        if self._api is not None and self._handle:
            self._api.free(self._handle)
            self._handle = None

    def __del__(self) -> None:  # pragma: no cover - interpreter teardown is nondeterministic
        try:
            self.close()
        except (AttributeError, OSError, RuntimeError) as exc:
            logger.debug("Rust stream buffer cleanup failed: %s", exc)
