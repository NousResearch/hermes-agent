"""Splitting a clip for editing and joining the renders back, against real ffmpeg on generated clips."""

from __future__ import annotations

import json
import shutil
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest

from plugins.video_gen.fal import timeline

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")

_X264 = ("-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p")


def _ffmpeg(*args: object) -> bytes:
    return subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, stdin=subprocess.DEVNULL,
                          capture_output=True).stdout


def _streams(path: Path) -> dict[str, dict]:
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(path)], check=True,
                         stdin=subprocess.DEVNULL, capture_output=True).stdout
    return {s["codec_type"]: s for s in json.loads(out)["streams"]}


def _luma(path: Path) -> list[int]:
    """Mean brightness of every frame, in the order a player shows them."""
    return list(_ffmpeg("-i", path, "-map", "0:v:0", "-vf", "scale=1:1:flags=area,format=gray", "-f", "rawvideo", "-"))


def _pcm(path: Path) -> bytes:
    return _ffmpeg("-i", path, "-map", "0:a:0", "-ac", 1, "-ar", 8000, "-f", "s16le", "-")


def _ramp(path: Path, seconds: float, *extra: object, rate: int = 24, size: str = "64x36") -> Path:
    """Brightness climbs steadily with time, so a frame's shade says when it was shot."""
    _ffmpeg("-f", "lavfi", "-i", f"color=black:s={size}:r={rate}:d={seconds}", *extra,
            "-vf", f"geq=lum='20+200*T/{seconds}':cb=128:cr=128", *_X264, path)
    return path


def _shots(path: Path, *lengths: float) -> Path:
    graph = ";".join(f"color={'black' if i % 2 else 'white'}:s=64x36:r=24:d={d}[s{i}]" for i, d in enumerate(lengths))
    pads = "".join(f"[s{i}]" for i in range(len(lengths)))
    _ffmpeg("-filter_complex", f"{graph};{pads}concat=n={len(lengths)}[v]", "-map", "[v]", *_X264, path)
    return path


@pytest.mark.parametrize("lengths, expected", [
    ((20,), [0, 20]),
    ((2,), [0, 2]),
    ((30.03,), [0, 721 / 24]),  # an NTSC "30 s" clip stays whole
    ((11.5, 24.25, 9.25), [0, 11.5, 35.75, 45]),  # two seamless cuts beat one mid-shot
    ((2, 38), [0, 20, 40]),  # a cut at 2 s would leave a piece too short to edit
    ((61,), None),
])
def test_plan_cuts_at_scene_changes_and_otherwise_evenly(tmp_path, lengths, expected):
    bounds = timeline.plan(_shots(tmp_path / "in.mp4", *lengths))
    if expected:
        assert bounds == pytest.approx(expected)
        return
    pieces = [b - a for a, b in pairwise(bounds)]
    assert bounds[0] == 0 and bounds[-1] == pytest.approx(sum(lengths))
    assert len(pieces) == 3 and max(pieces) - min(pieces) <= 1


def test_round_trip_keeps_every_moment_in_place_and_the_aac_bytes(tmp_path):
    source = _ramp(tmp_path / "in.mp4", 40, "-f", "lavfi", "-i", "sine=f=440:d=40", "-c:a", "aac")
    bounds = timeline.plan(source)
    pieces = timeline.prepare(source, bounds, tmp_path / "pieces")
    assert len(pieces) == len(bounds) - 1 == 2
    assert all(set(_streams(p)) == {"video"} for p in pieces)
    # A render comes back at another size and rate, and a little short.
    renders = []
    for i, piece in enumerate(pieces):
        renders.append(tmp_path / f"render{i}.mp4")
        _ffmpeg("-i", piece, "-vf", "setpts=PTS*0.98,scale=128:72,fps=30", *_X264, renders[-1])
    out = tmp_path / "out.mp4"
    timeline.finish(source, bounds, renders, out)

    video = _streams(out)["video"]
    assert (video["r_frame_rate"], video["nb_read_frames"], video["width"], video["height"]) == ("24/1", "960", 128, 72)
    assert max(abs(a - b) for a, b in zip(_luma(source), _luma(out), strict=True)) <= 3
    assert _pcm(out) == _pcm(source)


def test_short_clip_is_slowed_to_four_seconds_and_restored_silent(tmp_path):
    source = _ramp(tmp_path / "in.mp4", 1.5, rate=60)
    bounds = timeline.plan(source)
    [piece] = timeline.prepare(source, bounds, tmp_path)
    slowed = _luma(piece)
    assert len(slowed) == 96 and slowed[48] == pytest.approx(120, abs=5)
    out = tmp_path / "out.mp4"
    timeline.finish(source, bounds, [piece], out)
    assert set(_streams(out)) == {"video"}
    restored = _luma(out)
    assert len(restored) == 36 and restored[18] == pytest.approx(120, abs=5)


def test_phone_rotation_is_baked_in(tmp_path):
    flat = _ramp(tmp_path / "flat.mp4", 4)
    source = tmp_path / "in.mp4"
    _ffmpeg("-display_rotation", 90, "-i", flat, "-c", "copy", source)
    [piece] = timeline.prepare(source, timeline.plan(source), tmp_path)
    video = _streams(piece)["video"]
    assert (video["width"], video["height"]) == (36, 64) and not video.get("side_data_list")


def test_late_video_and_longer_foreign_audio_stay_in_sync(tmp_path):
    """Matroska, whose only duration covers the audio: the picture starts 1 s in and ends 2 s before the sound."""
    clip = _ramp(tmp_path / "clip.mp4", 5)
    source = tmp_path / "in.mkv"
    _ffmpeg("-itsoffset", 1, "-i", clip, "-f", "lavfi", "-i", "sine=f=440:d=8", "-map", 0, "-map", 1, "-c:v", "copy",
            "-c:a", "flac", source)
    bounds = timeline.plan(source)
    assert bounds == pytest.approx([0, 6], abs=0.05)
    out = tmp_path / "out.mp4"
    timeline.finish(source, bounds, timeline.prepare(source, bounds, tmp_path), out)
    luma = _luma(out)
    assert max(luma[:24]) - min(luma[:24]) <= 2 and luma[84] == pytest.approx(120, abs=4)  # 3.5 s in = middle of the ramp
    audio = _streams(out)["audio"]
    assert audio["codec_name"] == "aac" and float(audio["duration"]) == pytest.approx(8, abs=0.1)


def test_a_frame_held_across_a_boundary_is_still_shown_after_it(tmp_path):
    """Screen recordings store one long frame while nothing moves."""
    source = tmp_path / "in.mkv"
    _ffmpeg("-f", "lavfi", "-i", "color=black:s=64x36:r=1:d=40", "-vf", "geq=lum='if(lt(T,25),60,200)':cb=128:cr=128,select='eq(n,0)+gte(n,25)'",
            "-fps_mode", "vfr", *_X264, source)
    pieces = timeline.prepare(source, [0, 20, 40], tmp_path)
    assert [len(_luma(p)) for p in pieces] == [480, 480]
    luma = _luma(pieces[1])
    assert luma[100] == pytest.approx(luma[0], abs=2) and luma[130] - luma[0] > 100


def test_mpegts_piece_starts_on_its_own_first_frame(tmp_path):
    """ffmpeg's MPEG-TS seek lands on a later keyframe, which would freeze the start of the piece."""
    source = _ramp(tmp_path / "in.ts", 12, "-f", "lavfi", "-i", "sine=f=440:d=12", "-g", 48, "-c:a", "aac")
    pieces = timeline.prepare(source, [0, 5, 12], tmp_path)
    whole = [*_luma(pieces[0]), *_luma(pieces[1])]
    assert max(abs(a - b) for a, b in zip(_luma(source), whole)) <= 3


def test_mpegts_sound_that_starts_late_stays_late(tmp_path):
    source = _ramp(tmp_path / "in.ts", 5, "-itsoffset", 1, "-f", "lavfi", "-i", "sine=f=440:d=4", "-c:a", "aac")
    out = tmp_path / "out.mp4"
    bounds = timeline.plan(source)
    timeline.finish(source, bounds, timeline.prepare(source, bounds, tmp_path), out)
    streams = _streams(out)
    assert float(streams["audio"]["start_time"]) - float(streams["video"]["start_time"]) == pytest.approx(1, abs=0.05)
    assert max(abs(a - b) for a, b in zip(_luma(source), _luma(out))) <= 3


def test_missing_render_and_unreadable_source_are_refused(tmp_path):
    source = _ramp(tmp_path / "in.mp4", 4)
    out = tmp_path / "out.mp4"
    with pytest.raises(ValueError):
        timeline.finish(source, [0, 2, 4], [source], out)
    (tmp_path / "bad.mp4").write_bytes(b"not a video")
    with pytest.raises(RuntimeError, match="ffprobe failed"):
        timeline.plan(tmp_path / "bad.mp4")
    assert not out.exists()
