"""Explicit Astra routes for already materialized video_analyze inputs."""
import asyncio
import base64
import logging
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)
MODEL = "gpt-6.3-astra"


async def analyze(path, prompt, provider):
    if provider == "openai-codex":
        data = await asyncio.to_thread(path.read_bytes)
        parts = await asyncio.to_thread(_sample, data)
        note = "Visuals sampled at 1 fps, first 30 seconds only; " + (
            "audio included" if parts[-1]["type"] == "input_audio" else "no audio supplied"
        )
        parts.append({"type": "input_text", "text": f"{note}. {prompt}"})
        return await asyncio.to_thread(_codex, parts), note

    from agent.auxiliary_client import resolve_vision_provider_client

    _, client, model = await asyncio.to_thread(
        resolve_vision_provider_client, model=MODEL, async_mode=True
    )
    if model != MODEL or str(getattr(client, "base_url", "")).rstrip("/") != "https://api.openai.com/v1":
        raise ValueError("Hosted Astra video requires the OpenAI API endpoint and an API key")
    data = await asyncio.to_thread(path.read_bytes)
    uploaded = await client.files.create(
        file=("clip.mp4", data, "video/mp4"), purpose="user_data",
        expires_after={"anchor": "created_at", "seconds": 3600}, timeout=60,
    )
    try:
        response = await client.responses.create(
            model=MODEL, store=False, timeout=180,
            tools=[{"type": "video_read", "execution": "server"}],
            input=[{"role": "user", "content": [
                {"type": "input_video_reference", "execution": "server", "file_id": uploaded.id},
                {"type": "input_text", "text": prompt},
            ]}],
        )
        if response.status != "completed" or not response.output_text:
            raise ValueError("Astra returned no complete video analysis")
        return response.output_text, None
    finally:
        try:
            await client.files.delete(uploaded.id, timeout=15)
        except Exception:
            logger.warning("Astra video deletion failed; upload expires in one hour")


def _sample(data):
    """Decode a bounded excerpt, never a user path, playlist or remote URL."""
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "clip.mp4").write_bytes(data)
        command = [
            "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
            "-f", "mov", "-enable_drefs", "0", "-use_absolute_path", "0",
            "-threads", "1", "-t", "30", "-i", "clip.mp4",
        ]
        try:
            subprocess.run(command + [
                "-map", "0:V:0", "-vf", "fps=1:round=up,scale=640:640:force_original_aspect_ratio=decrease",
                "-frames:v", "30", "-q:v", "5", "frame%02d.jpg",
            ], cwd=work, timeout=30, check=True, stderr=subprocess.DEVNULL)
            parts = [{"type": "input_image", "image_url": _url(frame, "image/jpeg")}
                     for frame in sorted(work.glob("frame*.jpg"))]
            if not parts:
                raise ValueError("No visual frames decoded")
            audio = work / "audio.wav"
            result = subprocess.run(command + [
                "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-t", "30", "audio.wav",
            ], check=False, cwd=work, timeout=30, stderr=subprocess.DEVNULL)
            if result.returncode == 0 and audio.stat().st_size > 80:
                parts.append({"type": "input_audio", "audio_url": _url(audio, "audio/wav")})
            return parts
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("Cannot decode MP4; check FFmpeg installation and clip format") from exc


def _url(path, mime):
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _codex(parts):
    from agent.auxiliary_client import resolve_provider_client

    client, model = resolve_provider_client("openai-codex", model=MODEL, raw_codex=True)
    if client is None:
        raise ValueError("Sign in to Codex before analyzing video")
    with client:
        if str(client.base_url).rstrip("/") != "https://chatgpt.com/backend-api/codex":
            raise ValueError("Astra subscription video requires the Codex endpoint")
        with client.responses.create(
            model=model, stream=True, store=False, timeout=180,
            instructions="Analyze only the supplied excerpt. State sampling limitations.",
            input=[{"role": "user", "content": parts}],
        ) as stream:
            chunks = []
            for event in stream:
                if event.type == "response.output_text.delta":
                    chunks.append(event.delta)
                elif event.type == "response.completed" and chunks:
                    return "".join(chunks)
    raise ValueError("Codex did not complete the video analysis")
