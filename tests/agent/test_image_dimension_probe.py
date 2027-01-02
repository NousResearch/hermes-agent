"""Tests for header-only image dimension probing in ``agent.image_eviction_policy``."""

from __future__ import annotations

import base64

import pytest

from agent.image_eviction_policy import (
    MANY_IMAGE_DIMENSION_LIMIT,
    image_dimensions_from_bytes,
    image_max_side_from_data,
    image_within_many_image_limit,
    images_all_within_many_image_limit,
)


def _png_bytes(width: int, height: int, *, payload_bytes: int = 0) -> bytes:
    ihdr = b"IHDR" + width.to_bytes(4, "big") + height.to_bytes(4, "big") + b"\x08\x06\x00\x00\x00"
    return b"\x89PNG\r\n\x1a\n" + len(ihdr).to_bytes(4, "big") + ihdr + (b"\x00" * payload_bytes)


def _jpeg_sof0(width: int, height: int) -> bytes:
    # 3-component baseline SOF0 segment: length=17 (2 + 1 + 2 + 2 + 1 + 9)
    return (
        b"\xff\xc0"
        + (17).to_bytes(2, "big")
        + b"\x08"
        + height.to_bytes(2, "big")
        + width.to_bytes(2, "big")
        + b"\x03"
        + (b"\x00" * 9)
    )


class TestImageMaxSideFromData:
    @pytest.mark.parametrize("payload_bytes", [120, 30_000])
    def test_line_wrapped_base64_png_reads_dimensions(self, payload_bytes: int):
        """Standard RFC 2045 line-wrapped base64 (e.g. base64.encodebytes) must not fail
        padding checks when slicing the header probe prefix."""
        raw = _png_bytes(1568, 882, payload_bytes=payload_bytes)
        wrapped = base64.encodebytes(raw).decode("ascii")
        url = "data:image/png;base64," + wrapped

        assert image_max_side_from_data(url) == 1568
        assert image_within_many_image_limit(url) is True
        assert image_max_side_from_data(wrapped) == 1568

    def test_crlf_line_wrapped_base64_png_reads_dimensions(self):
        raw = _png_bytes(1456, 900, payload_bytes=30_000)
        wrapped_crlf = base64.encodebytes(raw).decode("ascii").replace("\n", "\r\n")
        url = "data:image/png;base64," + wrapped_crlf

        assert image_max_side_from_data(url) == 1456
        assert image_within_many_image_limit(url) is True

    @pytest.mark.parametrize(
        "prefix",
        [
            "DATA:image/png;BASE64,",
            "data:image/png;charset=utf-8;base64,",
            "data:image/png; base64,",
            "  data:image/png;base64,",
        ],
    )
    def test_case_insensitive_and_padded_data_url_headers(self, prefix: str):
        raw = _png_bytes(1200, 800)
        url = prefix + base64.b64encode(raw).decode("ascii")

        assert image_max_side_from_data(url) == 1200

    def test_non_base64_data_url_rejected(self):
        raw = _png_bytes(1200, 800)
        b64 = base64.b64encode(raw).decode("ascii")
        assert image_max_side_from_data("data:image/png," + b64) is None
        assert image_max_side_from_data("data:image/png;base64_invalid," + b64) is None

    def test_jpeg_sof_straddling_probe_boundary_reads_dimensions(self):
        """A JPEG whose SOF0 height/width fall inside the 24 KB decoded probe window must
        still resolve even when the trailing component table crosses the probe cutoff."""
        # Decoded 32 KB base64 prefix is 24,576 bytes. Place SOF0 10 bytes before the cutoff
        # so the 2-byte marker + 7-byte SOF header fit, while the 17-byte segment does not.
        app1_len = 24_576 - 10 - 4
        app1 = b"\xff\xe1" + app1_len.to_bytes(2, "big") + (b"\x00" * (app1_len - 2))
        jpeg = b"\xff\xd8" + app1 + _jpeg_sof0(1920, 1080) + b"\xff\xda\x00\x02\xff\xd9"
        url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")

        assert image_dimensions_from_bytes(jpeg) == (1920, 1080)
        assert image_max_side_from_data(url) == 1920
        assert image_within_many_image_limit(url) is True


class TestImageDimensionsFromBytes:
    def test_minimal_jpeg_sof_at_exact_buffer_end(self):
        minimal_sof = b"\xff\xd8\xff\xc0\x00\x0b\x08" + (720).to_bytes(2, "big") + (1280).to_bytes(2, "big")
        assert image_dimensions_from_bytes(minimal_sof) == (1280, 720)

    @pytest.mark.parametrize("standalone_marker", [0x01, 0xD0, 0xD7])
    def test_jpeg_standalone_markers_before_sof_do_not_desync(self, standalone_marker: int):
        jpeg = b"\xff\xd8\xff" + bytes([standalone_marker]) + _jpeg_sof0(1600, 900) + b"\xff\xda\x00\x02\xff\xd9"
        assert image_dimensions_from_bytes(jpeg) == (1600, 900)

    def test_jpeg_eoi_before_sof_returns_none(self):
        jpeg = b"\xff\xd8\xff\xd9" + _jpeg_sof0(800, 600)
        assert image_dimensions_from_bytes(jpeg) is None

    def test_zero_dimension_headers_fail_closed(self):
        """A zero width/height (e.g. corrupt header or JPEG DNL deferred height) has unknown
        true dimensions and must fail closed instead of classifying as within the 2000 px cap."""
        dnl_jpeg = b"\xff\xd8" + _jpeg_sof0(1000, 0) + b"\xff\xda\x00\x02\xff\xd9"
        zero_png = _png_bytes(0, 800)

        assert image_dimensions_from_bytes(dnl_jpeg) is None
        assert image_dimensions_from_bytes(zero_png) is None

        dnl_url = "data:image/jpeg;base64," + base64.b64encode(dnl_jpeg).decode("ascii")
        assert image_within_many_image_limit(dnl_url) is False
        assert images_all_within_many_image_limit([dnl_url]) is False

    def test_oversized_wrapped_image_stays_unsafe(self):
        raw = _png_bytes(MANY_IMAGE_DIMENSION_LIMIT + 1, 800, payload_bytes=30_000)
        url = "data:image/png;base64," + base64.encodebytes(raw).decode("ascii")
        assert image_max_side_from_data(url) == MANY_IMAGE_DIMENSION_LIMIT + 1
        assert image_within_many_image_limit(url) is False
