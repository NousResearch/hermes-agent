"""Real Apple Vision and subprocess deadline tests; no live screen or desktop input."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from hermes_platform.resolver.core import locate_command
from tools.computer_use import perception
from tools.computer_use.backend import CaptureResult

pytestmark = pytest.mark.platforms("macos")


@pytest.fixture(scope="module")
def helper(tmp_path_factory):
    compiler = locate_command("swiftc").command
    if not compiler:
        pytest.skip("Xcode command line tools are required for the real Apple Vision test")
    binary = tmp_path_factory.mktemp("ocr") / "elara-ocr"
    subprocess.run([*compiler, "-O", str(Path(perception.__file__).with_name("elara_ocr.swift")), "-o", str(binary)],
                   check=True, capture_output=True, timeout=120)
    # Warm a synthetic image, not the user's desktop; cold Vision initialization can take 25 seconds.
    warm = subprocess.run([str(binary), "--warmup"], capture_output=True, check=True, timeout=60)
    assert "Elara" in " ".join(row["text"] for row in json.loads(warm.stdout)["lines"])
    return binary


@pytest.mark.parametrize("size", [(800, 400), (1600, 800)])
def test_real_vision_preserves_top_left_image_coordinates(helper, size):
    scale = size[0] / 800
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", int(36 * scale))
    draw.text((80 * scale, 60 * scale), "Open Canvas 123", font=font, fill="black")
    draw.text((80 * scale, 280 * scale), "Save Document 456", font=font, fill="black")
    encoded = io.BytesIO()
    image.save(encoded, format="PNG")
    cap = CaptureResult(mode="som", width=size[0], height=size[1],
                        png_b64=base64.b64encode(encoded.getvalue()).decode())
    config = perception.PerceptionConfig(mode=perception.PerceptionMode.OCR, ocr_binary=str(helper), timeout=5)
    rows, truncated = perception._run_ocr(cap, config, *size)
    top = next(row for row in rows if "Open Canvas" in row["text"])
    bottom = next(row for row in rows if "Save Document" in row["text"])
    assert 60 * scale < top["center"][0] < 500 * scale
    assert 50 * scale < top["center"][1] < 130 * scale
    assert 270 * scale < bottom["center"][1] < 350 * scale
    assert top["center"][1] < bottom["center"][1]
    assert truncated == 0


def test_helper_bad_image_is_a_failure_not_empty_success(helper):
    result = subprocess.run([str(helper), "--stdin"], input=b"not an image", capture_output=True, timeout=5, check=False)
    assert result.returncode != 0
    assert result.stdout == b""


def test_deadline_terminates_and_reaps_the_helper(tmp_path):
    binary = tmp_path / "slow helper with spaces"
    binary.write_text(f"#!{sys.executable}\nimport threading\nthreading.Event().wait(30)\n")
    binary.chmod(0o700)
    cap = CaptureResult(mode="som", width=1, height=1, png_b64=base64.b64encode(b"image").decode())
    config = perception.PerceptionConfig(mode=perception.PerceptionMode.OCR, ocr_binary=str(binary), timeout=0.1)
    with pytest.raises(subprocess.TimeoutExpired):
        perception._run_ocr(cap, config, 1, 1)
