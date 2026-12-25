"""Dimension caps should preserve resolution before the byte-budget ladder."""

import base64
from io import BytesIO
import random

import pytest

pytest.importorskip("PIL")
from PIL import Image

from tools.vision_tools import _resize_image_for_vision, _vision_resize_steps


def _decode_size(data_url: str) -> tuple[int, int]:
    with Image.open(BytesIO(base64.b64decode(data_url.partition(",")[2]))) as output:
        return output.size


@pytest.mark.parametrize("size", [(1600, 900), (900, 1600), (4000, 2000), (1200, 12000)])
def test_dimension_only_resize_fits_long_edge_and_reports_scale(tmp_path, size):
    source = tmp_path / "capture.png"
    Image.new("RGB", size, (20, 40, 60)).save(source)
    original = source.read_bytes()
    scale = {}
    result = _resize_image_for_vision(
        source, mime_type="image/png", max_dimension=1568,
        max_base64_bytes=256 * 1024, scale_out=scale,
    )
    out_w, out_h = _decode_size(result)
    assert max(out_w, out_h) == 1568
    assert abs(out_w / out_h - size[0] / size[1]) < 0.01
    assert scale == dict(orig_width=size[0], orig_height=size[1],
                         new_width=out_w, new_height=out_h)
    assert len(result) <= 256 * 1024
    assert source.read_bytes() == original


@pytest.mark.parametrize("budget", [256 * 1024, 20 * 1024])
def test_byte_budget_can_shrink_further_after_dimension_fit(tmp_path, budget):
    source = tmp_path / "dense.png"
    Image.frombytes("RGB", (1600, 900), random.Random(0).randbytes(1600 * 900 * 3)).save(source)
    result = _resize_image_for_vision(
        source, mime_type="image/png", max_dimension=1568,
        max_base64_bytes=budget,
    )
    assert max(_decode_size(result)) < 1568
    assert len(result) <= budget


@pytest.mark.parametrize(
    ("size", "budget", "expected"),
    [
        ((4032, 3024), 256 * 1024, (1008, 756)),
        ((4000, 3000), 300_000, (1000, 750)),
        ((3200, 2400), 256 * 1024, (800, 600)),
    ],
)
def test_byte_bound_jpeg_falls_back_to_source_halving_rungs(tmp_path, size, budget, expected):
    """When the 1568px fit misses the byte budget, fall back to source-halving rungs."""
    source = tmp_path / f"noise_{size[0]}x{size[1]}.jpg"
    Image.frombytes("RGB", size, random.Random(7).randbytes(size[0] * size[1] * 3)).save(
        source, "JPEG", quality=95,
    )
    scale = {}
    result = _resize_image_for_vision(
        source, mime_type="image/jpeg", max_dimension=1568,
        max_base64_bytes=budget, force_jpeg=True, scale_out=scale,
    )
    assert _decode_size(result) == expected
    assert len(result) <= budget
    assert scale == dict(
        orig_width=size[0], orig_height=size[1],
        new_width=expected[0], new_height=expected[1],
    )


def test_compressible_4032x3024_jpeg_keeps_dimension_fit(tmp_path):
    """Compressible photos still retain the 1568px cap fit under the 256 KiB embed budget."""
    w, h = 4032, 3024
    rng = random.Random(42)
    # Coarse gradient + light grain: representative photo that compresses well at 1568px.
    small = Image.frombytes(
        "RGB",
        (504, 378),
        bytes(
            min(255, ((x * 220) // 504 + (y * 220) // 378) // 2 + rng.randrange(20))
            for y in range(378)
            for x in range(504)
            for _ in range(3)
        ),
    )
    source = tmp_path / "photo_4032x3024.jpg"
    small.resize((w, h), Image.BILINEAR).save(source, "JPEG", quality=92)
    scale = {}
    result = _resize_image_for_vision(
        source, mime_type="image/jpeg", max_dimension=1568,
        max_base64_bytes=256 * 1024, force_jpeg=True, scale_out=scale,
    )
    assert _decode_size(result) == (1568, 1176)
    assert len(result) <= 256 * 1024
    assert scale == dict(orig_width=w, orig_height=h, new_width=1568, new_height=1176)


def test_vision_resize_steps_ladder_and_edge_cases():
    steps, fit = _vision_resize_steps((4032, 3024), 1568)
    assert fit == (1568, 1176)
    assert steps == [(1568, 1176), (1008, 756), (504, 378), (252, 189), (126, 94)]

    # Exact 2x cap avoids duplicating the fitted rung while keeping four halvings.
    steps_2x, fit_2x = _vision_resize_steps((3136, 2352), 1568)
    assert fit_2x == (1568, 1176)
    assert steps_2x == [(1568, 1176), (784, 588), (392, 294), (196, 147), (98, 73)]

    # Very large sources still keep four under-cap rungs after entering max_dimension.
    steps_huge, fit_huge = _vision_resize_steps((16000, 12000), 1568)
    assert fit_huge == (1568, 1176)
    assert steps_huge == [(1568, 1176), (1000, 750), (500, 375), (250, 187), (125, 93)]

    # Extreme strips terminate cleanly without enlarging the narrow axis.
    assert _vision_resize_steps((60000, 64), 1568) == ([(60000, 64)], None)
    assert _vision_resize_steps((4000, 30), 1568) == ([(4000, 30)], None)
