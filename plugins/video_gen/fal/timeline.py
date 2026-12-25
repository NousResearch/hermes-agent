"""Cut a clip into Seedance-sized pieces with ffmpeg and join the edited pieces back onto its own timeline.

``plan`` picks the cuts, ``prepare`` writes the silent pieces to upload, ``finish`` joins the renders under the
original soundtrack. Every boundary is a tick of one 24 fps grid whose 0 is the container's start, so pieces neither
overlap nor drift against the audio, whatever frame rate the source or a render has.

Callers pass local files they have already vetted. Everything here blocks.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from hermes_platform.resolver import locate_command

FPS = 24
MIN_FRAMES, MAX_FRAMES = 4 * FPS, 30 * FPS
# A "30 s" NTSC clip runs 30.03 s. Up to this length it is sped up to 30 s rather than given a seam.
_ONE_PIECE_FRAMES = MAX_FRAMES + 2
_SCENE_THRESHOLD = 0.3
_TIMEOUT_SECONDS = 3600
_VIDEO = ("-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p")
_MP4 = ("-movflags", "+faststart", "-f", "mp4")


@dataclass(frozen=True)
class _Video:
    """The first real video stream (cover art excluded). Times are seconds from the container's start."""

    origin: float  # the container's start on its own clock
    start: float
    end: float
    keyframes: list[float]
    width: int
    height: int


def plan(source: Path) -> list[float]:
    """Boundaries in seconds, 0 and the end included. Pieces last 4-30 s, except that a source shorter than 4 s is one
    piece. Cuts land on scene changes where they can; the rest are spread evenly."""
    video = _probe(source)
    total = max(1, round(video.end * FPS))
    cuts = [0, total] if total <= _ONE_PIECE_FRAMES else _split(total, _scene_changes(source, video))
    return [frame / FPS for frame in cuts]


def prepare(source: Path, bounds: list[float], directory: Path) -> list[Path]:
    """One silent, upright 24 fps MP4 per piece, retimed into 4-30 s when the piece is outside it."""
    directory.mkdir(parents=True, exist_ok=True)
    video = _probe(source)
    pieces: list[Path] = []
    for index, (start, frames) in enumerate(_pieces(bounds)):
        target = min(max(frames, MIN_FRAMES), MAX_FRAMES)
        # Two keyframes back: MPEG-TS seeks can land one late, and the frame on screen at `start` (a variable-rate
        # source may have shown it long before) has to be decoded.
        seek = max(0.0, ([0.0, 0.0] + [t for t in video.keyframes if t <= start])[-2])
        piece = directory / f"piece-{index:03d}.mp4"
        square = "scale=trunc(iw*sar/2)*2:trunc(ih/2)*2,setsar=1"
        _ffmpeg("-noaccurate_seek", "-ss", f"{seek:.6f}", *_input(source, video), "-map", "0:V:0",
                "-vf", f"{_retime(start, target / frames, target)},{square}", *_VIDEO, *_MP4, str(piece))
        pieces.append(piece)
    return pieces


def finish(source: Path, bounds: list[float], renders: list[Path], output: Path) -> None:
    """Join the renders, each retimed to its piece's original length, with the source's soundtrack if it has one."""
    chains: list[str] = []
    inputs: list[str] = []
    size = ""
    for index, ((_, frames), render) in enumerate(zip(_pieces(bounds), renders, strict=True)):
        video = _probe(render)
        size = size or f"{video.width // 2 * 2}:{video.height // 2 * 2}"
        inputs += _input(render, video)
        chains.append(f"[{index}:V:0]{_retime(video.start, frames / FPS / (video.end - video.start), frames)},"
                      f"scale={size}:force_original_aspect_ratio=increase,crop={size},setsar=1,format=yuv420p[v{index}]")
    joined = "".join(f"[v{index}]" for index in range(len(renders)))
    graph = ";".join([*chains, f"{joined}concat=n={len(renders)}:v=1:a=0[v]"])
    # Only the first track: phones add a spatial-audio one that ffmpeg cannot decode.
    audio = _ffprobe(source, "a:0", "stream=codec_name").get("streams")
    sound: tuple[str, ...] = ()
    if audio:
        codec = ("copy",) if audio[0].get("codec_name") == "aac" else ("aac", "-b:a", "192k")
        sound = ("-map", f"{len(renders)}:a:0", "-c:a", *codec)
    try:
        _ffmpeg(*inputs, *_input(source, _probe(source)), "-filter_complex", graph, "-map", "[v]",
                *_VIDEO[1:], *sound, *_MP4, str(output))
    except RuntimeError:
        output.unlink(missing_ok=True)
        raise


def _split(total: int, scenes: set[int]) -> list[int]:
    """Cheapest path of 4-30 s steps from 0 to ``total``: fewest cuts inside a shot (each risks a visible seam), then
    fewest pieces, then the most even lengths."""
    nodes = sorted({0, total, *range(FPS, total, FPS), *(s for s in scenes if 0 < s < total)})
    best: dict[int, tuple[tuple[int, int, int], int]] = {0: ((0, 0, 0), 0)}
    oldest = 0
    for i, node in enumerate(nodes):
        while node - nodes[oldest] > MAX_FRAMES:
            oldest += 1
        seam = int(node != total and node not in scenes)
        options = []
        for start in nodes[oldest:i]:
            if node - start >= MIN_FRAMES and start in best:
                seams, count, squares = best[start][0]
                options.append(((seams + seam, count + 1, squares + (node - start) ** 2), start))
        if options:
            best[node] = min(options)
    path = [total]
    while path[-1]:
        path.append(best[path[-1]][1])
    return path[::-1]


def _scene_changes(source: Path, video: _Video) -> set[int]:
    """Grid ticks at which a new shot starts."""
    found = _ffmpeg(*_input(source, video), "-map", "0:V:0", "-vf",
                    f"fps={FPS}:start_time=0,scale=320:-2,select='gt(scene,{_SCENE_THRESHOLD})',metadata=print:file=-",
                    "-f", "null", "-")
    return {round(float(line.rpartition("pts_time:")[2]) * FPS) for line in found.splitlines() if "pts_time:" in line}


def _pieces(bounds: list[float]) -> list[tuple[float, int]]:
    """``(start seconds, length in frames)`` of each piece."""
    ticks = [round(bound * FPS) for bound in bounds]
    pieces = [(start / FPS, end - start) for start, end in pairwise(ticks)]
    if not pieces or min(frames for _, frames in pieces) < 1:
        raise ValueError("bounds must be increasing and hold at least two times")
    return pieces


def _input(path: Path, video: _Video) -> list[str]:
    """Input whose time 0 is the container's start. Left alone, ffmpeg restarts an MPEG-TS clock at whichever tracks are
    in use, which moves picture and sound apart; ``-copyts`` (in ``_ffmpeg``) turns that off."""
    return ["-itsoffset", f"{-video.origin:.6f}", "-i", str(path)]


def _retime(start: float, factor: float, frames: int) -> str:
    """Filters giving exactly ``frames`` grid frames from ``start`` seconds on, played ``factor`` times as long.
    Retiming comes before ``fps`` so a slowed high-rate source uses its extra frames instead of repeating some."""
    return (f"settb=AVTB,setpts=(PTS-{start * 1e6:.0f})*{factor:.9f},fps={FPS}:start_time=0,"
            f"tpad=stop=-1:stop_mode=clone,trim=end_frame={frames}")


def _probe(path: Path) -> _Video:
    data = _ffprobe(path, "V:0", "format=start_time:stream=width,height:packet=pts_time,duration_time,flags")
    origin = float(data.get("format", {}).get("start_time", 0))
    # Packets, not the header's duration: WebM recordings have none, and Matroska's covers the audio too.
    # "D" marks packets an edit list hides.
    shown = [(float(p["pts_time"]) - origin, float(p.get("duration_time", 0)), "K" in p["flags"])
             for p in data.get("packets", []) if "pts_time" in p and "D" not in p["flags"]]
    end = max((t + length for t, length, _ in shown), default=0.0)
    if end <= 0:
        raise ValueError(f"{path.name} has no readable video")
    stream = data["streams"][0]
    keyframes = sorted(t for t, _, key in shown if key)
    return _Video(origin, min(t for t, _, _ in shown), end, keyframes, stream["width"], stream["height"])


def _ffprobe(path: Path, stream: str, entries: str) -> dict[str, Any]:
    return json.loads(_run("ffprobe", "-select_streams", stream, "-show_entries", entries, "-of", "json", str(path)))


def _ffmpeg(*args: str) -> str:
    return _run("ffmpeg", "-y", "-copyts", *args)


def _run(tool: str, *args: str) -> str:
    command = locate_command(tool).command
    if not command:
        raise RuntimeError(f"{tool} is not installed; editing a clip needs it")
    try:
        done = subprocess.run([*command, "-v", "error", *args], stdin=subprocess.DEVNULL, capture_output=True, check=False,
                              encoding="utf-8", errors="replace", timeout=_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{tool} timed out") from exc
    if done.returncode:
        raise RuntimeError(f"{tool} failed: {done.stderr.strip()[-500:]}")
    return done.stdout
