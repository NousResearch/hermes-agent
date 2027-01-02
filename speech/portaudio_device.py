"""Find the PortAudio device a configured name means on Windows.

Windows lists each device once per audio system (MME, DirectSound, WASAPI, WDM-KS), so sounddevice
refuses the plain name of a microphone: "Multiple input devices found".
"""

from contextlib import suppress
import sys
from typing import Any

_MME_NAME_LENGTH = 31  # MME cuts device names here


def resolve_device(sd: Any, selector: int | str | None, kind: str) -> int | str | None:
    """The index of the one device *selector* names, when Windows lists it several times.

    What sounddevice resolves itself comes back unchanged, and so does a name that fits no device
    or several different ones: sounddevice then reports it.
    """
    if sys.platform != "win32" or not isinstance(selector, str):
        return selector

    def find(query: str) -> Any:  # sounddevice matches the words against "<device>, <audio system>"
        with suppress(ValueError):
            return sd.query_devices(query, kind)

    if find(selector):
        return selector
    # WASAPI has every device once, under its whole name: it says which device is meant.
    device = find(f"{selector} WASAPI")
    if not device:  # several contain the name: only the one called exactly that
        device = find(f"{selector}, Windows WASAPI")
        if not device or device["name"].lower() != selector.lower():
            return selector
    # Open it through MME, like the system default. Blocking reads (barge-in, wake word) return
    # silence through DirectSound and scrambled sound through WASAPI.
    return (find(f"{device['name'][:_MME_NAME_LENGTH]}, MME") or device)["index"]
