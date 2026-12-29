"""Windows AppContainer profile and SID lifecycle management."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import re
import threading
from typing import Any

ERROR_ALREADY_EXISTS = 183
HRESULT_ALREADY_EXISTS = 0x800700B7

_PROFILE_NAME = re.compile(r"[-_. A-Za-z0-9]+\Z")


class AppContainerProfile:
    """Owns an AppContainer SID and tracks profile creation ownership.

    close():
        Releases the SID returned by the Windows API.

    delete_profile():
        Releases the SID and deletes the profile only if this instance
        originally created it.

    Existing profiles are never automatically deleted.
    """

    def __init__(
        self,
        name: str,
        *,
        display_name: str = "Hermes Execution Isolation",
        description: str = "Hermes isolated code execution",
        api: Any = None,
    ) -> None:
        self._validate_name(name)

        if not isinstance(display_name, str) or not display_name:
            raise ValueError("display_name must be a non-empty string")

        if not isinstance(description, str) or not description:
            raise ValueError("description must be a non-empty string")

        if api is None:
            if not hasattr(ctypes, "WinDLL"):
                raise OSError("AppContainer profiles require Windows")

            api = ctypes.WinDLL("userenv", use_last_error=True)
            sid_api = ctypes.WinDLL("advapi32", use_last_error=True)
        else:
            # Preserve fake API compatibility for unit tests.
            sid_api = api

        self._api = api
        self._sid_api = sid_api
        self._name = name
        self._sid: int | None = None
        self._created_by_instance = False
        self._profile_exists = False
        self._lock = threading.RLock()

        self._configure_api()

        sid_output = ctypes.c_void_p()

        result = self._api.CreateAppContainerProfile(
            name,
            display_name,
            description,
            None,
            0,
            ctypes.byref(sid_output),
        )

        hresult = int(result) & 0xFFFFFFFF

        if hresult == 0:
            self._created_by_instance = True
            self._profile_exists = True

        elif hresult == HRESULT_ALREADY_EXISTS:
            result = self._api.DeriveAppContainerSidFromAppContainerName(
                name,
                ctypes.byref(sid_output),
            )

            if (int(result) & 0xFFFFFFFF) != 0:
                raise OSError(
                    int(result) & 0xFFFFFFFF,
                    "Failed to derive existing AppContainer SID",
                )

            self._profile_exists = True

        else:
            raise OSError(
                hresult,
                "Failed to create AppContainer profile",
            )

        if not sid_output.value:
            raise OSError("Windows returned an empty AppContainer SID")

        self._sid = int(sid_output.value)

    @staticmethod
    def _validate_name(name: str) -> None:
        if (
            not isinstance(name, str)
            or not 1 <= len(name) <= 64
            or not _PROFILE_NAME.fullmatch(name)
        ):
            raise ValueError("Invalid AppContainer profile name")

    def _configure_api(self) -> None:
        self._api.CreateAppContainerProfile.argtypes = [
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._api.CreateAppContainerProfile.restype = ctypes.c_long

        self._api.DeriveAppContainerSidFromAppContainerName.argtypes = [
            wintypes.LPCWSTR,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._api.DeriveAppContainerSidFromAppContainerName.restype = (
            ctypes.c_long
        )

        self._sid_api.FreeSid.argtypes = [ctypes.c_void_p]
        self._sid_api.FreeSid.restype = ctypes.c_void_p

        self._api.DeleteAppContainerProfile.argtypes = [
            wintypes.LPCWSTR,
        ]
        self._api.DeleteAppContainerProfile.restype = ctypes.c_long

    @property
    def name(self) -> str:
        return self._name

    @property
    def sid(self) -> int:
        with self._lock:
            if self._sid is None:
                raise RuntimeError("AppContainer SID has been released")
            return self._sid

    @property
    def created_by_instance(self) -> bool:
        return self._created_by_instance

    @property
    def profile_exists(self) -> bool:
        return self._profile_exists

    def close(self) -> None:
        """Release the SID memory. Does not delete the persistent profile."""
        with self._lock:
            if self._sid is None:
                return

            sid = self._sid
            result = self._sid_api.FreeSid(sid)

            if result:
                raise OSError("FreeSid failed")

            self._sid = None

    def delete_profile(self) -> bool:
        """Delete a profile created by this instance.

        Returns:
            True: profile deleted.
            False: profile was not owned by this instance.

        Raises:
            OSError: Windows failed to delete the profile.
        """
        with self._lock:
            self.close()

            if not self._created_by_instance:
                return False

            if not self._profile_exists:
                return True

            result = self._api.DeleteAppContainerProfile(self._name)
            hresult = int(result) & 0xFFFFFFFF

            if hresult != 0:
                raise OSError(
                    hresult,
                    "Failed to delete AppContainer profile; retry cleanup",
                )

            self._profile_exists = False
            self._created_by_instance = False
            return True

    def __enter__(self) -> "AppContainerProfile":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
