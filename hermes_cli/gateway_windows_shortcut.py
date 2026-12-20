"""Write Windows Shell Link (``.lnk``) files via COM ``IShellLinkW`` (no WSH).

Uses ``ole32.dll`` ``CoCreateInstance(CLSID_ShellLink)`` directly so Startup-folder
login items do not depend on VBScript or Windows Script Host (and therefore still
work when ``vbscript.dll`` is removed or WSH ``Enabled=0`` is enforced).
"""

from __future__ import annotations

import contextlib
import ctypes
from pathlib import Path
import sys
import uuid

_CLSID_SHELL_LINK = uuid.UUID("00021401-0000-0000-C000-000000000046")
_IID_ISHELL_LINK_W = uuid.UUID("000214F9-0000-0000-C000-000000000046")
_IID_IPERSIST_FILE = uuid.UUID("0000010B-0000-0000-C000-000000000046")

_CLSCTX_INPROC_SERVER = 0x1
_COINIT_APARTMENTTHREADED = 0x2
_RPC_E_CHANGED_MODE = -2147417850  # 0x80010106
_SW_SHOWMINNOACTIVE = 7


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_uuid(cls, value: uuid.UUID) -> _GUID:
        return cls.from_buffer_copy(value.bytes_le)


def _check_hr(hr: int, call: str) -> None:
    if hr < 0:
        raise OSError(f"{call} failed with HRESULT 0x{hr & 0xFFFFFFFF:08X}")


def _save_shell_link(
    output_path: str,
    *,
    target: str,
    arguments: str,
    working_dir: str,
    description: str,
) -> None:
    if sys.platform != "win32":
        raise RuntimeError("Windows Shell Link creation requires Windows")

    winfunctype = ctypes.WINFUNCTYPE  # type: ignore[attr-defined]
    ole32 = ctypes.WinDLL("ole32")  # type: ignore[attr-defined]
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    ole32.CoInitializeEx.restype = ctypes.c_long
    ole32.CoCreateInstance.argtypes = [
        ctypes.POINTER(_GUID),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(_GUID),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    ole32.CoCreateInstance.restype = ctypes.c_long
    ole32.CoUninitialize.argtypes = []
    ole32.CoUninitialize.restype = None

    def method(ptr: ctypes.c_void_p, index: int, restype, *argtypes):
        vtable = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return winfunctype(restype, ctypes.c_void_p, *argtypes)(vtable[index])

    def release(ptr: ctypes.c_void_p) -> None:
        if ptr and ptr.value:
            method(ptr, 2, ctypes.c_ulong)(ptr)

    hr_init = ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED)
    should_uninit = hr_init in (0, 1)
    if not should_uninit and hr_init != _RPC_E_CHANGED_MODE:
        _check_hr(hr_init, "CoInitializeEx")

    link = ctypes.c_void_p()
    persist = ctypes.c_void_p()
    try:
        clsid = _GUID.from_uuid(_CLSID_SHELL_LINK)
        iid_link = _GUID.from_uuid(_IID_ISHELL_LINK_W)
        iid_persist = _GUID.from_uuid(_IID_IPERSIST_FILE)
        _check_hr(
            ole32.CoCreateInstance(
                ctypes.byref(clsid), None, _CLSCTX_INPROC_SERVER, ctypes.byref(iid_link), ctypes.byref(link)
            ),
            "CoCreateInstance(CLSID_ShellLink)",
        )
        # IShellLinkW vtable offsets (shobjidl_core.h): SetDescription=7,
        # SetWorkingDirectory=9, SetArguments=11, SetShowCmd=15, SetPath=20.
        _check_hr(method(link, 20, ctypes.c_long, ctypes.c_wchar_p)(link, target), "IShellLinkW::SetPath")
        _check_hr(method(link, 11, ctypes.c_long, ctypes.c_wchar_p)(link, arguments), "IShellLinkW::SetArguments")
        if working_dir:
            _check_hr(
                method(link, 9, ctypes.c_long, ctypes.c_wchar_p)(link, working_dir),
                "IShellLinkW::SetWorkingDirectory",
            )
        if description:
            _check_hr(
                method(link, 7, ctypes.c_long, ctypes.c_wchar_p)(link, description),
                "IShellLinkW::SetDescription",
            )
        _check_hr(
            method(link, 15, ctypes.c_long, ctypes.c_int)(link, _SW_SHOWMINNOACTIVE),
            "IShellLinkW::SetShowCmd",
        )
        _check_hr(
            method(link, 0, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))(
                link, ctypes.byref(iid_persist), ctypes.byref(persist)
            ),
            "QueryInterface(IPersistFile)",
        )
        # IPersistFile::Save is vtable offset 6.
        _check_hr(method(persist, 6, ctypes.c_long, ctypes.c_wchar_p, ctypes.c_int)(persist, output_path, 1), "IPersistFile::Save")
    finally:
        release(persist)
        release(link)
        if should_uninit:
            ole32.CoUninitialize()


def write_shortcut(
    path: Path,
    *,
    target: str,
    arguments: str = "",
    working_dir: str = "",
    description: str = "",
    staging: Path | None = None,
) -> None:
    """Atomically write ``path`` via ``staging``, always removing the staging file on exit."""
    if path.suffix.lower() != ".lnk":
        raise ValueError(f"shortcut path must end with .lnk: {path}")
    stage = staging if staging is not None else path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        _save_shell_link(str(stage), target=target, arguments=arguments, working_dir=working_dir, description=description)
        stage.replace(path)
    finally:
        with contextlib.suppress(OSError):
            stage.unlink(missing_ok=True)
