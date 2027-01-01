"""Windows PortAudio input-device disambiguation by HostAPI priority.

PortAudio on Windows exposes the same physical microphone once per HostAPI
(MME, Windows DirectSound, Windows WASAPI, Windows WDM-KS). Passing a device
name string directly to ``sounddevice.InputStream`` or ``sd.query_devices``
fails with ``ValueError: Multiple input devices match`` whenever more than one
HostAPI lists that hardware. Electron/Chromium ``enumerateDevices()`` can also
prepend virtual-endpoint prefixes (``"Default - "``, ``"Communications - "``)
or append USB bus suffixes to the label saved in ``voice.input_device`` /
``wake_word.input_device``.

On Windows, :func:`resolve_input_device` normalizes those names and picks a
deterministic input device index ranked by HostAPI preference:
``Windows WASAPI > PortAudio default hostapi > MME > Windows DirectSound > Windows WDM-KS``.
Integer indices, system-default selectors, and non-Windows platforms pass
through unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
import sys
from typing import Any

# Virtual endpoint prefixes prepended by Windows / Chromium enumerateDevices().
_WINDOWS_VIRTUAL_PREFIXES: tuple[str, ...] = (
    "default - ",
    "communications - ",
    "默认 - ",
    "通信 - ",
)
_WINDOWS_DEFAULT_ALIASES = frozenset({"default", "communications"})

# Windows MME truncates device names to MAXPNAMELEN - 1 (31 UTF-16 code units).
_MME_MAX_NAME_LEN = 31

# HostAPI name tokens in strict preference order (WASAPI is rank 0, PortAudio
# default hostapi is rank 1, then this table, with unknown APIs above WDM-KS).
_HOSTAPI_TOKEN_RANKS: tuple[tuple[str, int], ...] = (
    ("MME", 2),
    ("DIRECTSOUND", 3),
    ("WDM-KS", 5),
    ("WDMKS", 5),
)
_UNKNOWN_HOSTAPI_RANK = 4


def _current_platform() -> str:
    return sys.platform


def _input_channels(info: Any) -> int:
    raw = (
        info.get("max_input_channels")
        if isinstance(info, dict)
        else getattr(info, "max_input_channels", 0)
    )
    if isinstance(raw, bool) or raw is None:
        return 0
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def _device_name(info: Any) -> str:
    raw = (
        info.get("name")
        if isinstance(info, dict)
        else getattr(info, "name", "")
    )
    return str(raw or "").strip()


def _device_index(info: Any, fallback: int) -> int:
    raw = (
        info.get("index")
        if isinstance(info, dict)
        else getattr(info, "index", None)
    )
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else fallback


def _device_hostapi_index(info: Any) -> int | None:
    raw = (
        info.get("hostapi")
        if isinstance(info, dict)
        else getattr(info, "hostapi", None)
    )
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else None


def _normalize_name(name: str) -> str:
    return " ".join(name.strip().lower().split())


def _strip_virtual_prefix(name: str) -> str:
    """Strip Windows/Chromium virtual endpoint prefixes (e.g. ``Default - ``)."""
    cleaned = name.strip()
    while True:
        lowered = cleaned.lower()
        matched = next(
            (
                prefix
                for prefix in _WINDOWS_VIRTUAL_PREFIXES
                if lowered.startswith(prefix) or lowered == prefix.rstrip()
            ),
            None,
        )
        if matched is None:
            return cleaned
        cleaned = cleaned[len(matched) :].strip()


def _default_hostapi_index(sd: Any) -> int | None:
    raw: Any = None
    with suppress(Exception):
        raw = getattr(getattr(sd, "default", None), "hostapi", None)
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else None


def _extract_hostapi_name(info: Any) -> str:
    if isinstance(info, dict):
        return str(info.get("name") or "")
    return str(getattr(info, "name", "") or "") if info is not None else ""


def _hostapi_name(sd: Any, hostapi_index: int | None, cache: dict[int, str]) -> str:
    if hostapi_index is None:
        return ""
    if hostapi_index in cache:
        return cache[hostapi_index]
    name = ""
    with suppress(Exception):
        name = _extract_hostapi_name(sd.query_hostapis(hostapi_index))
    if not name:
        with suppress(Exception):
            apis = sd.query_hostapis()
            if isinstance(apis, Sequence) and not isinstance(apis, (str, bytes)):
                if 0 <= hostapi_index < len(apis):
                    name = _extract_hostapi_name(apis[hostapi_index])
    cache[hostapi_index] = name
    return name


def _hostapi_rank(
    sd: Any,
    hostapi_index: int | None,
    default_hostapi: int | None,
    cache: dict[int, str],
) -> int:
    """Rank Windows HostAPIs: WASAPI > default hostapi > MME > DirectSound > other > WDM-KS."""
    upper = _hostapi_name(sd, hostapi_index, cache).upper()
    if "WASAPI" in upper:
        return 0
    if default_hostapi is not None and hostapi_index == default_hostapi:
        return 1
    for token, rank in _HOSTAPI_TOKEN_RANKS:
        if token in upper:
            return rank
    return _UNKNOWN_HOSTAPI_RANK


def _is_suffix_or_truncated_prefix(needle: str, candidate: str) -> bool:
    """Match Chromium's ``"<name> (vid:pid)"`` suffix or MME's 31-char truncation."""
    if len(candidate) < 6 or not needle.startswith(candidate):
        return False
    if len(needle) == len(candidate):
        return True
    return not needle[len(candidate)].isalnum() or len(candidate) == _MME_MAX_NAME_LEN


def _match_input_devices(
    devices: Sequence[Any],
    needle: str,
) -> list[tuple[int, Any]]:
    """Return the highest-specificity tier of matching input devices.

    Tier precedence: exact normalized match > substring match > suffix-stripped
    or MME-truncated prefix match. Output-only devices are ignored.
    """
    exact: list[tuple[int, Any]] = []
    substring: list[tuple[int, Any]] = []
    prefix: list[tuple[int, Any]] = []
    for pos, dev in enumerate(devices):
        if _input_channels(dev) <= 0:
            continue
        low = _normalize_name(_device_name(dev))
        if not low:
            continue
        entry = (_device_index(dev, pos), dev)
        if low == needle:
            exact.append(entry)
        elif needle in low:
            substring.append(entry)
        elif _is_suffix_or_truncated_prefix(needle, low):
            prefix.append(entry)
    return exact or substring or prefix


def _ensure_sounddevice(sd: Any) -> Any:
    if sd is not None:
        return sd
    with suppress(Exception):
        from tools.tts_tool import _import_sounddevice  # health: allow PLC0415 -- lazy: the audio extra is optional

        return _import_sounddevice()
    return None


def _query_device_list(sd: Any) -> Sequence[Any] | None:
    if sd is None:
        return None
    devices: Any = None
    with suppress(Exception):
        devices = sd.query_devices()
    if isinstance(devices, Sequence) and not isinstance(devices, (str, bytes)):
        return devices
    return None


def resolve_input_device(
    selector: int | str | None,
    sd: Any = None,
    *,
    platform: str | None = None,
) -> int | str | None:
    """Resolve a PortAudio input selector to an unambiguous device index on Windows.

    - ``None``, booleans, and empty/whitespace strings map to ``None`` (system default).
    - Integer indices and ASCII digit strings (e.g. ``"3"``) map to ``int``.
    - Non-Windows platforms pass non-numeric string selectors through unchanged.
    - On Windows, virtual endpoint prefixes (``"Default - "``, ``"Communications - "``)
      are stripped and matching input-capable devices are disambiguated by exactness
      first, then HostAPI priority (``WASAPI > default hostapi > MME > DirectSound > WDM-KS``).
    - Unmatched names (or PortAudio query failures) return the stripped string selector
      so callers report PortAudio's standard not-found error.
    """
    if selector is None or isinstance(selector, bool):
        return None
    if isinstance(selector, int):
        return selector
    raw = str(selector).strip()
    if not raw:
        return None
    if raw.isascii() and raw.isdigit():
        return int(raw)

    active_platform = _current_platform() if platform is None else platform
    if active_platform != "win32":
        return raw

    cleaned = _strip_virtual_prefix(raw)
    needle = _normalize_name(cleaned)
    if not needle or needle in _WINDOWS_DEFAULT_ALIASES:
        return None

    sd = _ensure_sounddevice(sd)
    devices = _query_device_list(sd)
    if devices is None:
        return raw

    candidates = _match_input_devices(devices, needle)
    if not candidates:
        return raw
    if len(candidates) == 1:
        return candidates[0][0]

    default_hostapi = _default_hostapi_index(sd)
    hostapi_cache: dict[int, str] = {}
    candidates.sort(
        key=lambda item: (
            _hostapi_rank(sd, _device_hostapi_index(item[1]), default_hostapi, hostapi_cache),
            item[0],
        )
    )
    return candidates[0][0]
