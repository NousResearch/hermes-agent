#!/usr/bin/env python3
"""Generate music or sound effects through fal.ai's queue API.

Usage:
    python fal_music.py --list
    python fal_music.py --model elevenlabs-music --prompt "warm lofi hip hop, vinyl crackle" --duration 30 -o track.mp3
    python fal_music.py --model minimax-music-3 --prompt "upbeat synthpop, female vocals" \
        --lyrics "[verse]\\nNeon lights..." --duration 90 -o song.wav
    python fal_music.py --model elevenlabs-sfx --prompt "heavy wooden door creaks open" --duration 4 -o door.mp3
    python fal_music.py --model lyria3 --prompt "cinematic orchestral swell" --dry-run   # print payload, no call

Requires ``FAL_MUSIC_KEY`` (https://fal.ai/dashboard/keys) and the ``fal-client`` package;
run it with ``"$(hermes pm environment fal-music --extra fal)"`` as the interpreter. Hermes never passes its own ``FAL_KEY`` to the terminal,
so that name works only in a shell outside Hermes. Each model's payload builder only emits keys its
fal OpenAPI schema declares; unsupported knobs are dropped, never forwarded.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import sys
import urllib.request
from typing import Any, Optional

# ── Model catalog ────────────────────────────────────────────────────────────
# ``build`` maps the generic CLI knobs onto the endpoint's declared input schema.
# ``duration`` is (min, max) seconds or None when the endpoint has no length knob.


def _elevenlabs_music(a: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {"prompt": a.prompt, "output_format": "mp3_44100_128"}
    if a.duration is not None:
        payload["music_length_ms"] = int(a.duration * 1000)
    if a.instrumental:
        payload["force_instrumental"] = True
    if a.seed is not None:
        payload["seed"] = a.seed
    return payload


def _minimax_music_3(a: argparse.Namespace) -> dict[str, Any]:
    # ``lyrics`` is required; an instrumental track is expressed as an [inst] body.
    payload: dict[str, Any] = {"prompt": a.prompt, "lyrics": a.lyrics or "[inst]"}
    if a.duration is not None:
        payload["duration"] = a.duration
    if a.seed is not None:
        payload["seed"] = a.seed
    return payload


def _minimax_music_26(a: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {"prompt": a.prompt}
    if a.lyrics:
        payload["lyrics"] = a.lyrics
    if a.instrumental:
        payload["is_instrumental"] = True
    return payload


def _lyria3(a: argparse.Namespace) -> dict[str, Any]:
    return {"prompt": a.prompt}  # prompt-only surface; no duration or seed knobs


def _lyria3_negative(a: argparse.Namespace) -> dict[str, Any]:
    # Lyria 3 / 3 Pro honor negative_prompt; 3.5 declares it but documents it as unsupported.
    payload = _lyria3(a)
    if a.negative_prompt:
        payload["negative_prompt"] = a.negative_prompt
    return payload


def _stable_audio_3(a: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {"prompt": a.prompt, "output_format": "mp3"}
    if a.duration is not None:
        payload["duration"] = a.duration
    if a.seed is not None:
        payload["seed"] = a.seed
    if a.negative_prompt:
        payload["negative_prompt"] = a.negative_prompt
    return payload


def _ace_step(a: argparse.Namespace) -> dict[str, Any]:
    # ``tags`` carries the style prompt; lyrics default to instrumental.
    payload: dict[str, Any] = {"tags": a.prompt, "lyrics": a.lyrics or "[inst]"}
    if a.duration is not None:
        payload["duration"] = a.duration
    if a.seed is not None:
        payload["seed"] = a.seed
    return payload


def _mureka_song(a: argparse.Namespace) -> dict[str, Any]:
    # Lyrics-to-song when lyrics are given (the prompt then steers style); prompt-to-song otherwise.
    payload: dict[str, Any] = {"prompt": a.prompt}
    if a.lyrics:
        payload["lyrics"] = a.lyrics
    if a.duration is not None:
        payload["duration"] = int(a.duration)
    return payload


def _mureka_song_v9(a: argparse.Namespace) -> dict[str, Any]:
    payload = _mureka_song(a)
    payload.pop("duration", None)  # v9 song declares no duration knob
    return payload


def _elevenlabs_sfx(a: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {"text": a.prompt}
    if a.duration is not None:
        payload["duration_seconds"] = a.duration
    if a.loop:
        payload["loop"] = True
    return payload


MODELS: dict[str, dict[str, Any]] = {
    "elevenlabs-music": {
        "endpoint": "elevenlabs/music/v2.5", "build": _elevenlabs_music, "duration": (10, 300), "ext": "mp3",
        "kind": "music (vocals or instrumental)", "lyrics": False,
        "notes": "Best overall quality; $0.60 per output minute (rounded up). Prompt-driven; use --instrumental to forbid vocals; --seed for repeatable takes.",
    },
    "minimax-music-3": {
        "endpoint": "minimax/music-3", "build": _minimax_music_3, "duration": (1, 300), "ext": "wav",
        "kind": "full songs from lyrics + style", "lyrics": True,
        "notes": "Up to 5 min, 44.1 kHz WAV, seedable. Lyrics support [intro]/[verse]/[chorus] tags; pass none for instrumental.",
    },
    "minimax-music-2.6": {
        "endpoint": "fal-ai/minimax-music/v2.6", "build": _minimax_music_26, "duration": None, "ext": "mp3",
        "kind": "songs from lyrics + style", "lyrics": True,
        "notes": "Previous MiniMax generation; no duration knob, --instrumental supported.",
    },
    "lyria3": {
        "endpoint": "fal-ai/lyria3", "build": _lyria3_negative, "duration": None, "ext": "mp3",
        "kind": "~30s music clips", "lyrics": False,
        "notes": "Google Lyria 3. Prompt plus optional --negative-prompt (no duration or seed). Also returns generated lyrics when applicable.",
    },
    "lyria3-pro": {
        "endpoint": "fal-ai/lyria3/pro", "build": _lyria3_negative, "duration": None, "ext": "mp3",
        "kind": "~30s music clips, higher fidelity", "lyrics": False,
        "notes": "Google Lyria 3 Pro. Same surface as lyria3 (prompt + --negative-prompt).",
    },
    "lyria3.5": {
        "endpoint": "google/lyria-3.5", "build": _lyria3, "duration": None, "ext": "mp3",
        "kind": "music clips, newest Lyria", "lyrics": False,
        "notes": "Google Lyria 3.5 (fal, Sep 2026). Prompt only: negative prompts are declared but documented as unsupported, so they are not sent.",
    },
    "mureka-9.6": {
        "endpoint": "mureka/v9.6/generate/song", "build": _mureka_song, "duration": (120, 300), "ext": "mp3",
        "kind": "full songs from lyrics or a prompt", "lyrics": True,
        "notes": "Newest Mureka (fal, Dec 2026), same price as 9.5: $0.15 per song with --lyrics, $0.50 prompt-only. --duration 120-300 s, else model-decided.",
    },
    "mureka-9.5": {
        "endpoint": "mureka/v9.5/generate/song", "build": _mureka_song, "duration": (120, 300), "ext": "mp3",
        "kind": "full songs from lyrics or a prompt", "lyrics": True,
        "notes": "Mureka 9.5. $0.15 per song with --lyrics, $0.50 prompt-only. --duration 120-300 s, else model-decided.",
    },
    "mureka-9": {
        "endpoint": "mureka/v9/generate/song", "build": _mureka_song_v9, "duration": None, "ext": "mp3",
        "kind": "cheap full songs from lyrics or a prompt", "lyrics": True,
        "notes": "Mureka 9 (fal, Oct 2026). $0.045 per song with --lyrics (cheapest vocal songs here), $0.30 prompt-only.",
    },
    "mureka-9-instrumental": {
        "endpoint": "mureka/v9/generate/instrumental", "build": _lyria3, "duration": None, "ext": "mp3",
        "kind": "instrumental tracks", "lyrics": False,
        "notes": "Mureka 9 instrumental; $0.045 per track. Prompt only, up to 1,024 characters.",
    },
    "stable-audio-3": {
        "endpoint": "fal-ai/stable-audio-3/medium/text-to-audio", "build": _stable_audio_3, "duration": (1, 380), "ext": "mp3",
        "kind": "instrumental music, long form", "lyrics": False,
        "notes": "Stability AI, 1.4B, licensed training data, up to ~6 min. Supports --negative-prompt and --seed.",
    },
    "ace-step": {
        "endpoint": "fal-ai/ace-step", "build": _ace_step, "duration": (5, 240), "ext": "wav",
        "kind": "cheap songs from tags + lyrics", "lyrics": True,
        "notes": "Open-source ACE-Step; $0.0002 per second (~83 min per $1). Prompt is a comma-separated tag list.",
    },
    "seed-audio": {
        "endpoint": "bytedance/seed-audio-1.5/text-to-audio", "build": _lyria3, "duration": None, "ext": "mp3",
        "kind": "voiced scenes: dialogue + music + SFX", "lyrics": False,
        "notes": "ByteDance Seed Audio 1.5 (fal, Nov 30 2026); $0.15 per output minute, up to 6 min. Speech-led: the prompt MUST quote the lines to speak (fal rejects music/SFX-only prompts), plus speaker, emotion, pace, effects and [Ns-Ms] timing (2,048 chars max). Length is model-decided.",
    },
    "elevenlabs-sfx": {
        "endpoint": "elevenlabs/sound-effects/v3", "build": _elevenlabs_sfx, "duration": (0.5, 30), "ext": "mp3",
        "kind": "sound effects", "lyrics": False,
        "notes": "ElevenLabs SFX v3 (fal, Nov 2026). 0.5-30 s effects; --loop for seamless loops. Duration inferred from the prompt when omitted.",
    },
    "elevenlabs-sfx-v2": {
        "endpoint": "fal-ai/elevenlabs/sound-effects/v2", "build": _elevenlabs_sfx, "duration": (0.5, 22), "ext": "mp3",
        "kind": "sound effects, previous generation", "lyrics": False,
        "notes": "ElevenLabs SFX v2. Same knobs as elevenlabs-sfx, 0.5-22 s.",
    },
}

DEFAULT_MODEL = "elevenlabs-music"
# Longest generation (stable-audio-3, ~6 min of audio) plus queueing; a wedged job must not block the turn forever.
SUBSCRIBE_TIMEOUT_S = 900


def _positive_seconds(value: str) -> float:
    """A sign typo must fail before billing, not clamp to the model minimum and generate."""
    seconds = float(value)
    if seconds <= 0:
        raise argparse.ArgumentTypeError(f"--duration must be positive, got {value}")
    return seconds


def clamp_duration(model: str, duration: Optional[float]) -> Optional[float]:
    """Clamp into the model's declared range; None when the model has no length knob."""
    rng = MODELS[model]["duration"]
    if duration is None or rng is None:
        return None
    lo, hi = rng
    return max(lo, min(hi, duration))


def build_payload(model: str, args: argparse.Namespace) -> dict[str, Any]:
    meta = MODELS[model]
    requested = args.duration
    args.duration = clamp_duration(model, args.duration)
    payload = meta["build"](args)
    # Knobs the endpoint never declared are dropped, not forwarded; say so once so a user notices.
    ignored = [flag for flag, value, present in (
        ("duration", requested, requested is not None and not any(k in payload for k in ("duration", "duration_seconds", "music_length_ms"))),
        ("seed", args.seed, args.seed is not None and "seed" not in payload),
        ("negative-prompt", args.negative_prompt, bool(args.negative_prompt) and "negative_prompt" not in payload),
        ("instrumental", args.instrumental, args.instrumental and payload.get("lyrics") != "[inst]"
         and not any(k in payload for k in ("force_instrumental", "is_instrumental"))),
        ("loop", args.loop, args.loop and "loop" not in payload),
    ) if present]
    if ignored:
        print(f"note: {model} has no knob for --{', --'.join(ignored)}; ignored", file=sys.stderr)
    return payload


def _audio_url(result: dict[str, Any]) -> str:
    audio = result.get("audio") or result.get("audio_file") or {}
    if isinstance(audio, dict) and audio.get("url"):
        return audio["url"]
    if isinstance(audio, str):
        return audio
    raise SystemExit(f"No audio URL in result: {json.dumps(result)[:400]}")


def _download(url: str, output: str) -> None:
    """Save *url* to *output* only once it arrived whole, so a dropped connection never leaves half a track."""
    partial = f"{output}.part"
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, open(partial, "wb") as fh:
            shutil.copyfileobj(resp, fh)
            expected = resp.headers.get("Content-Length")
            if expected and fh.tell() < int(expected):
                raise OSError(f"connection dropped after {fh.tell()} of {expected} bytes")
        os.replace(partial, output)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)


def _reserve(path: str) -> str:
    """Create and return *path*, or the first ``-2``, ``-3``… variant that does not exist yet. Created at
    once, so runs in parallel get different names."""
    stem, ext = os.path.splitext(path)
    n = 1
    while True:
        try:
            open(path, "x").close()
            return path
        except FileExistsError:
            n += 1
            path = f"{stem}-{n}{ext}"


def _progress(message: str) -> None:
    """To stderr at once: a killed run must still say where the paid job is."""
    print(message, file=sys.stderr, flush=True)


def generate(model: str, payload: dict[str, Any], output: Optional[str]) -> dict[str, Any]:
    try:
        import fal_client
    except ImportError:
        raise SystemExit("fal-client not installed: run this with \"$(hermes pm environment fal-music --extra fal)\"")
    key = os.environ.get("FAL_MUSIC_KEY") or os.environ.get("FAL_KEY")
    if not key:
        raise SystemExit("FAL_MUSIC_KEY is not set (https://fal.ai/dashboard/keys)")
    if output:  # checked before the call: nothing is billed for an unusable path
        if os.path.isdir(output):
            raise SystemExit(f"output path is a directory: {output}")
        try:
            os.makedirs(os.path.dirname(output), exist_ok=True)
        except OSError as exc:
            raise SystemExit(f"cannot create the output directory: {exc}") from exc
    try:
        result = fal_client.SyncClient(key=key).subscribe(
            MODELS[model]["endpoint"], arguments=payload, with_logs=False, client_timeout=SUBSCRIBE_TIMEOUT_S,
            on_enqueue=lambda request_id: _progress(f"queued: request_id={request_id}"))
    except Exception as exc:  # fal_client raises its own HTTP error types; surface the message, not a traceback
        raise SystemExit(f"fal request failed ({MODELS[model]['endpoint']}): {exc}") from exc
    url = _audio_url(result)
    try:  # the generation is already billed: a failed download must still say where the audio lives
        _progress(f"generated: {url}")
        output = output or _reserve(os.path.abspath(f"fal-music-{model}.{MODELS[model]['ext']}"))
        _download(url, output)
    except (OSError, http.client.HTTPException) as exc:
        if output and os.path.exists(output) and not os.path.getsize(output):
            os.unlink(output)  # the reserved name of a take that never arrived
        raise SystemExit(f"generated, but saving {url} to {output} failed: {exc}") from exc
    extra = {k: v for k, v in result.items() if k not in ("audio", "audio_file")}
    return {"output": output, "url": url, "model": model, "endpoint": MODELS[model]["endpoint"], **extra}


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="list models and exit")
    p.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS), help=f"model id (default {DEFAULT_MODEL})")
    p.add_argument("--prompt", help="style / content description (tags for ace-step, effect text for elevenlabs-sfx)")
    p.add_argument("--lyrics", help="lyrics with [verse]/[chorus] structure tags (models with lyrics support)")
    p.add_argument("--duration", type=_positive_seconds, help="target length in seconds (clamped to the model's range)")
    p.add_argument("--seed", type=int, help="seed (models that declare one)")
    p.add_argument("--negative-prompt", help="qualities to avoid (stable-audio-3, lyria3, lyria3-pro)")
    p.add_argument("--instrumental", action="store_true", help="no vocals (elevenlabs-music, minimax-music-2.6)")
    p.add_argument("--loop", action="store_true", help="seamless loop (elevenlabs-sfx only)")
    p.add_argument("--dry-run", action="store_true", help="print the endpoint + payload and exit without calling fal")
    p.add_argument("-o", "--output", help="output file path (default ./fal-music-<model>.<ext>, numbered when it exists; -o overwrites)")
    a = p.parse_args(argv)

    if a.list:
        for mid, m in MODELS.items():
            rng = m["duration"]
            span = f"{rng[0]}-{rng[1]}s" if rng else "fixed"
            print(f"{mid:20} {m['endpoint']:46} {span:10} lyrics={'y' if m['lyrics'] else 'n'}  {m['kind']}")
            print(f"{'':20} {m['notes']}")
        return 0
    if not a.prompt:
        p.error("--prompt is required")
    if a.lyrics and not MODELS[a.model]["lyrics"]:
        print(f"note: {a.model} ignores --lyrics (prompt-only model)", file=sys.stderr)

    payload = build_payload(a.model, a)
    if a.dry_run:
        print(json.dumps({"endpoint": MODELS[a.model]["endpoint"], "payload": payload}, indent=2))
        return 0
    # Absolute, so the printed path can go straight into a MEDIA: reply.
    output = os.path.abspath(a.output) if a.output else None
    print(json.dumps(generate(a.model, payload, output), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
