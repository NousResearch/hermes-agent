#!/usr/bin/env python3
"""Download YouTube subtitles as SRT using yt-dlp."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse


TIMESTAMP_RE = re.compile(
    r"^(?P<start>\d{2}:\d{2}:\d{2}[.,]\d{3})\s+-->\s+"
    r"(?P<end>\d{2}:\d{2}:\d{2}[.,]\d{3})"
)


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        stdin=subprocess.DEVNULL,
        timeout=180,
    )


def normalize_url(url: str) -> str:
    url = url.strip()
    if not urlparse(url).scheme:
        url = "https://" + url
    host = (urlparse(url).hostname or "").lower()
    if host != "youtu.be" and host != "youtube.com" and not host.endswith(".youtube.com"):
        raise ValueError(f"Not a YouTube URL: {url}")
    return url


def get_metadata(yt_dlp: str, url: str) -> dict:
    result = run_command(
        [
            yt_dlp,
            "--no-warnings",
            "--no-playlist",
            "--skip-download",
            "--dump-single-json",
            url,
        ]
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "yt-dlp metadata extraction failed")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Could not parse yt-dlp metadata: {exc}") from exc


def language_keys(language: str) -> list[str]:
    if language.endswith("-orig"):
        return [language]
    return [language, f"{language}-orig"]


def select_captions(data: dict, requested: str | None) -> tuple[str, list[dict], str]:
    manual = data.get("subtitles") or {}
    automatic = data.get("automatic_captions") or {}

    if requested:
        languages = [requested]
    else:
        languages = ["it", "en"]

    for language in languages:
        for key in language_keys(language):
            if manual.get(key):
                return key, manual[key], "manual"
        for key in reversed(language_keys(language)):
            if automatic.get(key):
                return key, automatic[key], "automatic"

    if not requested:
        for source, mapping in (("manual", manual), ("automatic", automatic)):
            for key in sorted(mapping):
                if mapping[key]:
                    return key, mapping[key], source

    available = sorted(set(manual) | set(automatic))
    raise RuntimeError(
        "No subtitles found. Available languages: " + (", ".join(available) if available else "none")
    )


def choose_format(captions: list[dict]) -> str:
    extensions = {item.get("ext") for item in captions}
    for extension in ("srt", "vtt"):
        if extension in extensions:
            return extension
    raise RuntimeError("Captions are available only in unsupported formats: " + ", ".join(sorted(map(str, extensions))))


def normalize_timestamp(value: str) -> str:
    return re.sub(r"\.(\d{3})$", r",\1", value)


def convert_vtt_to_srt(source: Path, destination: Path) -> None:
    text = source.read_text(encoding="utf-8-sig", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    cues: list[tuple[str, str, str]] = []

    for block in re.split(r"\n\s*\n", text):
        lines = block.splitlines()
        timestamp_index = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timestamp_index is None:
            continue
        match = TIMESTAMP_RE.match(lines[timestamp_index].strip())
        if not match:
            continue
        content = "\n".join(lines[timestamp_index + 1 :]).strip()
        if content:
            cues.append(
                (
                    normalize_timestamp(match.group("start")),
                    normalize_timestamp(match.group("end")),
                    content,
                )
            )

    if not cues:
        raise RuntimeError(f"No cues found in subtitle file: {source}")

    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for index, (start, end, content) in enumerate(cues, start=1):
            handle.write(f"{index}\n{start} --> {end}\n{content}\n\n")


def download_srt(
    yt_dlp: str,
    data: dict,
    url: str,
    language: str,
    captions: list[dict],
    source: str,
    output_dir: Path,
) -> Path:
    extension = choose_format(captions)
    video_id = data.get("id") or "youtube-video"
    subtitle_flag = "--write-subs" if source == "manual" else "--write-auto-subs"

    with tempfile.TemporaryDirectory(prefix=".yt-srt-", dir=output_dir) as temporary_directory:
        temporary_path = Path(temporary_directory)
        output_template = str(temporary_path / f"{video_id}.%(ext)s")
        result = run_command(
            [
                yt_dlp,
                "--no-warnings",
                "--no-playlist",
                "--skip-download",
                subtitle_flag,
                "--sub-lang",
                language,
                "--sub-format",
                extension,
                "--output",
                output_template,
                data.get("webpage_url") or url,
            ]
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Subtitle download failed")

        files = [path for path in temporary_path.iterdir() if path.is_file()]
        if not files:
            raise RuntimeError("yt-dlp finished but produced no subtitle file")

        downloaded = next((path for path in files if path.suffix.lower() == f".{extension}"), files[0])
        destination = output_dir / f"{video_id}.{language}.srt"
        if destination.exists():
            destination.unlink()

        if downloaded.suffix.lower() == ".srt":
            shutil.move(str(downloaded), str(destination))
        else:
            convert_vtt_to_srt(downloaded, destination)

    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument("--lang", help="Preferred language code, for example it or en")
    parser.add_argument(
        "--output-dir",
        default=str(Path.home() / "Documents" / "youtube-srt"),
        help="Directory for the SRT file",
    )
    args = parser.parse_args()

    try:
        yt_dlp = shutil.which("yt-dlp")
        if not yt_dlp:
            raise RuntimeError("yt-dlp is not installed or not on PATH")

        url = normalize_url(args.url)
        output_dir = Path(args.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        data = get_metadata(yt_dlp, url)
        language, captions, source = select_captions(data, args.lang)
        srt_path = download_srt(yt_dlp, data, url, language, captions, source, output_dir)

        print(
            json.dumps(
                {
                    "title": data.get("title"),
                    "url": data.get("webpage_url") or url,
                    "video_id": data.get("id"),
                    "language": language,
                    "source": source,
                    "srt_path": str(srt_path),
                    "duration_seconds": data.get("duration"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
