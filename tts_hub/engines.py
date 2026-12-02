"""Edge TTS + AivisSpeech generation with a strict fallback contract.

- Normal text: Edge first (online, unofficial endpoint — no secrets, ever), Aivis fallback.
- Sensitive text (or an always-local profile): Aivis ONLY. Edge sees ZERO connection attempts.
- Every engine failing: silent WAV + a rotated errors.log entry. The caller never raises.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import hashlib
import json
import struct
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from tts_hub.config import GlobalConfig, ProfileConfig
from tts_hub.errors import get_logger

ENGINE_GENERATOR = Callable[["SpeechRequest", GlobalConfig], Path]

SILENT_WAV_SECONDS = 0.2
SILENT_WAV_RATE = 8000


@dataclasses.dataclass(frozen=True)
class SpeechRequest:
    text: str
    profile: str
    engine: str
    voice: str
    style: str
    speed: float
    pitch: float
    volume: float
    out_path: str
    fmt: str


@dataclasses.dataclass(frozen=True)
class GenerationResult:
    path: str
    engine_used: Optional[str]
    attempts: tuple[str, ...]


def silent_wav_bytes() -> bytes:
    samples = int(SILENT_WAV_SECONDS * SILENT_WAV_RATE)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + samples * 2,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        SILENT_WAV_RATE,
        SILENT_WAV_RATE,
        2,
        16,
        b"data",
        samples * 2,
    )
    return header + b"\x00" * (samples * 2)


def _write_silence(out_path: str) -> str:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(silent_wav_bytes())
    return str(out)


# --- Edge TTS ---------------------------------------------------------------
def generate_edge(req: SpeechRequest, cfg: GlobalConfig) -> Path:
    edge_tts = _import_edge_tts()
    rate = f"{max(-50, min(100, int((req.speed - 1.0) * 100))):+d}%"
    pitch = f"{int(req.pitch):+d}Hz"
    volume = f"{max(-100, min(100, int((req.volume - 1.0) * 100))):+d}%"
    timeout = float(cfg.edge.get("timeout_seconds", 8))

    async def _run() -> None:
        communicate = edge_tts.Communicate(
            req.text, req.voice, rate=rate, pitch=pitch, volume=volume
        )
        await communicate.save(req.out_path)

    def _with_deadline() -> None:
        run = lambda: asyncio.run(_run())
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(run).result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            raise RuntimeError(f"edge tts timed out after {timeout:g}s") from None
        except RuntimeError:
            run()

    _with_deadline()
    out = Path(req.out_path)
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError("edge tts produced no output")
    return out


def _import_edge_tts():
    import edge_tts

    return edge_tts


# --- AivisSpeech Engine (VOICEVOX-compatible local HTTP) --------------------
def _aivis_get(base_url: str, path: str, timeout: float = 30) -> bytes:
    request = urllib.request.Request(base_url.rstrip("/") + path, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _aivis_post(base_url: str, path: str, body: bytes, timeout: float = 120) -> bytes:
    request = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def resolve_aivis_style_id(base_url: str, speaker_hint: str, style_hint: str) -> int:
    """Resolve (speaker, style) hints to a style id via /speakers; first speaker when unset."""
    speakers = json.loads(_aivis_get(base_url, "/speakers"))
    if not speakers:
        raise RuntimeError("aivis engine has no speakers loaded (model not installed?)")
    wanted = speaker_hint or speakers[0]["name"]
    speaker = next((s for s in speakers if s["name"] == wanted), None)
    if speaker is None:
        raise RuntimeError(f"aivis speaker not found: {wanted!r}")
    styles = speaker.get("styles") or []
    if not styles:
        raise RuntimeError(f"aivis speaker {wanted!r} has no styles")
    if style_hint:
        for style in styles:
            style_id_value = style.get("styleId", style.get("id"))
            if (
                str(style.get("name")) == style_hint
                or str(style_id_value) == style_hint
            ):
                return int(style_id_value)
        raise RuntimeError(f"aivis style not found: {style_hint!r} on {wanted!r}")
    first = styles[0]
    return int(first.get("styleId", first.get("id")))


def generate_aivis(req: SpeechRequest, cfg: GlobalConfig) -> Path:
    base_url = cfg.aivis.get("base_url", "http://127.0.0.1:10101")
    style_id = resolve_aivis_style_id(base_url, req.voice, req.style)
    query_params = urllib.parse.urlencode({"speaker": style_id, "text": req.text})
    query = _aivis_post(base_url, f"/audio_query?{query_params}", b"")
    query = _apply_aivis_params(json.loads(query), req)
    wav = _aivis_post(
        base_url,
        f"/synthesis?{urllib.parse.urlencode({'speaker': style_id})}",
        json.dumps(query, ensure_ascii=False).encode("utf-8"),
    )
    out = Path(req.out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() in (".wav", ""):
        out.write_bytes(wav)
    else:
        _convert_audio(wav, ".wav", out)
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError("aivis produced no output")
    return out


def _apply_aivis_params(query: dict, req: SpeechRequest) -> dict:
    if req.speed and req.speed != 1.0:
        query["speedScale"] = max(0.5, min(2.0, req.speed))
    if req.pitch:
        query["pitchScale"] = max(0.0, min(2.0, 1.0 + req.pitch / 100.0))
    if req.volume and req.volume != 1.0:
        query["volumeScale"] = max(0.0, min(2.0, req.volume))
    return query


def _find_tool(tool: str) -> Optional[str]:
    from tts_hub.playback import find_media_tool

    return find_media_tool(tool)


def _convert_audio(data: bytes, from_suffix: str, out_path: Path) -> None:
    tmp_in = out_path.with_suffix(from_suffix)
    tmp_in.write_bytes(data)
    ffmpeg = _find_tool("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(f"ffmpeg not found; cannot write {out_path.suffix}")
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(tmp_in), str(out_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=60,
    )


# --- Selection and fallback -------------------------------------------------
_ENGINE_TABLE: dict[str, ENGINE_GENERATOR] = {
    "edge": generate_edge,
    "aivis": generate_aivis,
}


def resolve_engine_chain(
    profile: ProfileConfig, cfg: GlobalConfig, sensitive: bool
) -> tuple[str, ...]:
    if sensitive or profile.always_local or profile.engine == "aivis":
        return ("aivis",)
    if profile.engine == "edge":
        return cfg.engine_order or ("edge", "aivis")
    return (profile.engine,)


def cache_key(req: SpeechRequest) -> str:
    material = json.dumps(
        [req.engine, req.voice, req.style, req.speed, req.pitch, req.volume, req.text],
        ensure_ascii=False,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def generate_speech(
    text: str,
    profile: ProfileConfig,
    cfg: GlobalConfig,
    *,
    out_path: str,
    sensitive: bool = False,
    engine_map: Optional[dict[str, Optional[ENGINE_GENERATOR]]] = None,
) -> GenerationResult:
    """Try the chain in order; on total failure write silence and log. Never raises."""
    logger = get_logger()
    attempts: list[str] = []
    chain = resolve_engine_chain(profile, cfg, sensitive)
    for name in chain:
        generator = (engine_map or {}).get(name, _ENGINE_TABLE.get(name))
        if generator is None:
            attempts.append(f"{name}:unavailable")
            continue
        req = SpeechRequest(
            text=text,
            profile=profile.name,
            engine=name,
            voice=(profile.voice if name == "edge" else (profile.aivis_speaker or "")),
            style=profile.aivis_style,
            speed=profile.speed,
            pitch=profile.pitch,
            volume=profile.volume,
            out_path=out_path,
            fmt=Path(out_path).suffix.lstrip("."),
        )
        try:
            started = time.monotonic()
            path = generator(req, cfg)
            logger.info(
                "generated profile=%s engine=%s chars=%d ms=%d",
                profile.name,
                name,
                len(text),
                int((time.monotonic() - started) * 1000),
            )
            return GenerationResult(
                path=str(path), engine_used=name, attempts=tuple(attempts)
            )
        except Exception as exc:
            # boundary: any engine failure (network, subprocess, HTTP) must fall through, not raise
            attempts.append(f"{name}:{type(exc).__name__}")
            logger.error(
                "engine failed profile=%s engine=%s chars=%d error=%s",
                profile.name,
                name,
                len(text),
                exc,
                exc_info=True,
            )
    logger.warning(
        "all engines failed profile=%s attempts=%s chars=%d",
        profile.name,
        ",".join(attempts),
        len(text),
    )
    return GenerationResult(
        path=_write_silence(out_path), engine_used=None, attempts=tuple(attempts)
    )
