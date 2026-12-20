"""Opt-in local perception of an already-authorized capture; never captures or sends input.

AX handles belong to the driver. OCR observations deliberately do not acquire element indices:
their centers live in the exact captured image, the coordinate space of window-targeted input.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import math
import subprocess
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

from hermes_constants import get_hermes_home
from hermes_platform.host.facts import os_family
from hermes_platform.resolver.core import locate_command
from tools.computer_use.backend import CaptureResult, UIElement

logger = logging.getLogger(__name__)


class PerceptionMode(str, Enum):
    OFF = "off"
    AUTO = "auto"
    OCR = "ocr"


@dataclass(frozen=True)
class PerceptionConfig:
    mode: PerceptionMode = PerceptionMode.OFF
    ocr_binary: str = ""
    timeout: float = 1.5
    automatic_vision: bool = False
    ocr_apps: tuple[str, ...] = ()

    @classmethod
    def parse(cls, config: dict[str, Any]) -> PerceptionConfig:
        raw = config.get("local_perception", {})
        if not isinstance(raw, dict):
            return cls()
        try:
            mode = PerceptionMode(raw.get("mode", "off"))
            timeout = float(raw.get("ocr_timeout_seconds", 1.5))
        except (TypeError, ValueError):
            return cls()
        if not math.isfinite(timeout):
            return cls()
        apps = raw.get("ocr_apps", [])
        return cls(mode, str(raw.get("ocr_binary") or get_hermes_home() / "bin" / "elara-ocr"),
                   max(0.1, min(timeout, 5.0)), raw.get("vision_fallback") == "auto",
                   tuple(a.casefold() for a in apps if isinstance(a, str)) if isinstance(apps, list) else ())


@dataclass(frozen=True)
class LocalObservation:
    tier: str
    status: str
    elapsed_ms: float
    note: str
    ocr: tuple[dict[str, Any], ...] = ()
    use_vision: bool = False
    truncated: int = 0

    def payload(self) -> dict[str, Any]:
        return {"perception": {"tier": self.tier, "status": self.status, "elapsed_ms": self.elapsed_ms,
                               "needs_vision": self.status != "ok", "ocr_truncated": self.truncated},
                **({"ocr": list(self.ocr)} if self.ocr else {})}


def _config() -> PerceptionConfig:
    # health: allow PLC0415 -- config is loaded only for an opted-in perception candidate, not during tool discovery
    from hermes_cli.config import load_config_readonly

    config = load_config_readonly() or {}
    computer_use = config.get("computer_use", {})
    return PerceptionConfig.parse(computer_use if isinstance(computer_use, dict) else {})


def useful_ax(elements: list[UIElement]) -> bool:
    """Conservative evidence of content, not a claim that AX describes every pixel.

    Window chrome and containers alone must not hide an empty SwiftUI/custom canvas.
    A partially accessible app can force OCR with ocr_apps, or request explicit vision.
    """
    controls = {"AXButton", "AXTextField", "AXTextArea", "AXCheckBox", "AXRadioButton",
                "AXPopUpButton", "AXComboBox", "AXSlider", "AXLink", "AXMenuItem", "AXRow", "AXCell"}
    chrome = {"close", "minimize", "minimise", "zoom", "full screen", "fullscreen"}
    labelled = [e for e in elements if e.label.strip() and e.label.strip().casefold() not in chrome
                and e.attributes.get("subrole") not in {"AXCloseButton", "AXMinimizeButton", "AXZoomButton"}]
    return (sum(e.role in controls for e in labelled) >= 2
            or sum(e.role in {"AXStaticText", "AXTextArea"} for e in labelled) >= 5)


def _parse_ocr(data: str, width: int, height: int) -> tuple[tuple[dict[str, Any], ...], int]:
    """Validate the helper protocol and clamp roundoff; never guess a display scale or origin."""
    payload = json.loads(data)
    if (not isinstance(payload, dict) or payload.get("version") != 1
            or payload.get("width") != width or payload.get("height") != height
            or not isinstance(payload.get("lines"), list)):
        raise ValueError("OCR image dimensions or protocol do not match the captured image")
    rows = []
    for line in payload["lines"]:
        if not isinstance(line, dict):
            raise ValueError("invalid OCR line")
        text, box, confidence = line.get("text"), line.get("bounds"), line.get("confidence")
        if (not isinstance(text, str) or not isinstance(box, list) or len(box) != 4
                or any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n)
                       for n in [*box, confidence])):
            raise ValueError("invalid OCR geometry")
        x, y, w, h = box
        if (not 0 <= confidence <= 1 or w <= 0 or h <= 0 or x < -1 or y < -1
                or x + w > width + 1 or y + h > height + 1):
            raise ValueError("OCR bounds outside the captured image")
        if confidence < 0.3 or not text.strip():
            continue
        left, top = max(0, math.floor(x)), max(0, math.floor(y))
        right, bottom = min(width, math.ceil(x + w)), min(height, math.ceil(y + h))
        if right <= left or bottom <= top:
            continue
        rows.append({"text": text[:500], "confidence": round(confidence, 3),
                     "bounds": [left, top, right - left, bottom - top],
                     "center": [min(width - 1, (left + right) // 2), min(height - 1, (top + bottom) // 2)],
                     "coordinate_space": "screenshot_pixels",
                     **({"text_truncated": True} if len(text) > 500 else {})})
    return tuple(rows[:100]), max(0, len(rows) - 100)


def _run_ocr(cap: CaptureResult, config: PerceptionConfig, width: int, height: int
             ) -> tuple[tuple[dict[str, Any], ...], int]:
    command = locate_command(config.ocr_binary).command
    if not command:
        raise FileNotFoundError("elara-ocr helper is not installed")
    raw = base64.b64decode(cap.png_b64 or "", validate=True)
    # health: allow PLC0415 -- the local macOS subprocess path must not pull POSIX terminal dependencies into tool discovery
    from terminal_backends.local import served_profile_child_env

    # Bytes travel over stdin: no shared /tmp screenshot, no shell interpolation, no second screen read.
    completed = subprocess.run([*command, "--stdin"], input=raw, capture_output=True,
                               timeout=config.timeout, check=True,
                               env=served_profile_child_env(inherit_credentials=False))
    if len(completed.stdout) > 2_000_000:
        raise ValueError("OCR output exceeds the protocol budget")
    return _parse_ocr(completed.stdout.decode("utf-8"), width, height)


def perceive_capture(cap: CaptureResult, width: int, height: int) -> LocalObservation | None:
    """Only SOM routed to auxiliary vision calls this. Explicit modes/native image delivery stay unchanged."""
    if os_family() != "darwin" or cap.mode != "som":
        return None
    config = _config()
    if config.mode == PerceptionMode.OFF:
        return None
    started = time.monotonic()
    hint = ("Local perception is partial: for images, charts, color, layout, or a missing target, "
            "call capture(mode='vision') on the same app/window. Never infer action success from OCR alone.")
    if (config.mode == PerceptionMode.AUTO and cap.app.casefold() not in config.ocr_apps
            and useful_ax(cap.elements)):
        return LocalObservation("ax", "ok", round((time.monotonic() - started) * 1000, 2),
                                "Local AX perception; auxiliary vision skipped. " + hint)
    status, rows, truncated = "empty", (), 0
    try:
        rows, truncated = _run_ocr(cap, config, width, height)
        status = "ok" if rows else "empty"
    except subprocess.TimeoutExpired:
        status = "timeout"
    except FileNotFoundError:
        status = "unavailable"
    except (OSError, ValueError, binascii.Error, subprocess.CalledProcessError):
        logger.debug("computer_use local OCR failed", exc_info=True)
        status = "error"
    note = ("Local Apple Vision OCR; auxiliary vision skipped. OCR entries are text observations, not AX elements. "
            "Use an OCR center only as coordinate=[x,y] for this captured window, never as element=. "
            "OCR coordinates already use screenshot pixels; do not apply bounds_scale. " if rows else
            f"Local OCR {status}; " + ("falling back to auxiliary vision. " if config.automatic_vision else
                                      "no automatic auxiliary call; request mode='vision' if needed. "))
    return LocalObservation("ocr", status, round((time.monotonic() - started) * 1000, 2), note + hint,
                            rows, status != "ok" and config.automatic_vision, truncated)
