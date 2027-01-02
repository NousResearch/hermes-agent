"""Invariants for skills/creative/baoyu-infographic/scripts/locked_photo.py.

A supplied photo is placed, never regenerated: the pixels inside the placement
rectangle are the source photo's pixels, nothing outside it changes, the source
file is untouched, and a photo that does not fit asks for a crop decision
instead of being cropped.
"""

import hashlib
import json
import random
import sys
from pathlib import Path

from PIL import Image

SCRIPTS_DIR = (
    Path(__file__).resolve().parents[2] / "skills" / "creative" / "baoyu-infographic" / "scripts"
)
sys.path.insert(0, str(SCRIPTS_DIR))

import locked_photo


def _fixtures(tmp_path):
    rng = random.Random(34)
    photo = Image.new("RGB", (60, 80))
    photo.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(60 * 80)])
    photo_path = tmp_path / "portrait.png"
    photo.save(photo_path)
    layout = Image.new("RGB", (200, 240), (250, 244, 228))
    layout.paste((210, 210, 210), (70, 80, 130, 160))
    layout_path = tmp_path / "layout.png"
    layout.save(layout_path)
    return photo, photo_path, layout, layout_path


def test_output_and_sidecars_cannot_overwrite_inputs(tmp_path):
    _, photo, _, layout = _fixtures(tmp_path)
    original = photo.read_bytes()
    args = ["place", "--layout", str(layout), "--photo", str(photo), "--rect", "70,80,60,80"]
    assert locked_photo.main([*args, "--out", str(photo)]) == 2
    assert photo.read_bytes() == original
    (tmp_path / "flyer.proof.png").hardlink_to(photo)
    out = tmp_path / "flyer.png"
    assert locked_photo.main([*args, "--out", str(out)]) == 2
    assert not out.exists()
    assert photo.read_bytes() == original


def test_placed_photo_pixels_are_the_source_and_nothing_else_changes(tmp_path, capsys):
    photo, photo_path, layout, layout_path = _fixtures(tmp_path)
    source_sha = hashlib.sha256(photo_path.read_bytes()).hexdigest()
    out = tmp_path / "out" / "flyer.png"

    rc = locked_photo.main([
        "place", "--layout", str(layout_path), "--photo", str(photo_path),
        "--rect", "70,80,60,80", "--out", str(out),
    ])

    assert rc == 0
    result = Image.open(out).convert("RGB")
    assert result.crop((70, 80, 130, 160)).tobytes() == photo.tobytes()
    outside = result.copy()
    outside.paste((0, 0, 0), (70, 80, 130, 160))
    expected_outside = layout.copy()
    expected_outside.paste((0, 0, 0), (70, 80, 130, 160))
    assert outside.tobytes() == expected_outside.tobytes()
    manifest = json.loads(out.with_name("flyer.manifest.json").read_text(encoding="utf-8-sig"))
    assert manifest["source"]["sha256"] == source_sha
    assert hashlib.sha256(photo_path.read_bytes()).hexdigest() == source_sha
    assert manifest["edits"] == {
        "crop": None, "background_removed": False, "recolored": False, "scaling": "none",
    }
    assert out.with_name("flyer.proof.png").exists()

    # Editing a single placed pixel is caught by verify.
    r, g, b = photo.getpixel((20, 20))
    result.putpixel((90, 100), (255 - r, 255 - g, 255 - b))
    result.save(out)
    capsys.readouterr()
    assert locked_photo.main(["verify", "--out", str(out)]) == 4


def test_photo_that_does_not_fit_asks_for_a_crop_decision(tmp_path, capsys):
    _, photo_path, _, layout_path = _fixtures(tmp_path)
    out = tmp_path / "out" / "flyer.png"
    base = ["place", "--layout", str(layout_path), "--photo", str(photo_path),
            "--rect", "50,80,100,80", "--out", str(out)]

    assert locked_photo.main(base) == 3
    decision = json.loads(capsys.readouterr().out)
    assert decision["status"] == "needs_crop_decision"
    assert not out.parent.exists()

    # A crop box without the user's authorization is refused, never applied.
    assert decision["suggested_crop"] == [0, 16, 60, 48]
    assert locked_photo.main([*base, "--crop", "0,16,60,48"]) == 2
    assert not out.parent.exists()

    assert locked_photo.main([*base, "--allow-crop", "--crop", "0,16,60,48"]) == 0
    manifest = json.loads(out.with_name("flyer.manifest.json").read_text(encoding="utf-8-sig"))
    assert manifest["edits"]["crop"] == [0, 16, 60, 48]
    assert manifest["checks"]["ok"] is True
