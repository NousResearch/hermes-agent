"""tts_hub command line: the Hermes command-provider seam (``generate``) plus manual control.

``python -m tts_hub <sub>`` — speak/stop/pause/resume/status/voices/sample/mode/set/generate
and ``aivis start|stop``. ``_engine_map_override`` lets tests inject fake generators; it is
None in normal runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional

from tts_hub import aivis_runtime
from tts_hub.cache import AudioCache
from tts_hub.config import home, load_config, profile_config, save_profile
from tts_hub.engines import (
    SpeechRequest,
    cache_key,
    generate_aivis,
    generate_speech,
    silent_wav_bytes,
)
from tts_hub.errors import get_logger
from tts_hub.modes import SpeakMode, parse_mode, select_sentences
from tts_hub.sensitivity import judge_text
from tts_hub.shaping import shape_text

_engine_map_override: Optional[dict] = None

SAMPLE_SENTENCE = "こんにちは。これは音声ハブのテスト再生です。"


def _engine_map() -> Optional[dict]:
    return _engine_map_override


def _dictionary() -> dict[str, str]:
    path = home() / "dictionary.json"
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            get_logger().error("dictionary.json is not valid JSON; ignored")
    return {}


def _cache(global_cfg) -> AudioCache:
    settings = global_cfg.cache
    return AudioCache(
        home() / "cache",
        max_bytes=int(settings.get("max_bytes", 200 * 1024 * 1024)),
        ttl_days=float(settings.get("ttl_days", 7)),
    )


def _speakable_text(raw: str, profile, cfg) -> tuple:
    """(speakable text, selected sentence count) honoring the profile's mode."""
    sentences = shape_text(raw, _dictionary())
    selected = select_sentences(sentences, parse_mode(profile.mode))
    return "。".join(selected), len(selected)


def cache_key_from(text: str, profile) -> str:
    probe = SpeechRequest(
        text=text,
        profile=profile.name,
        engine=profile.engine,
        voice=profile.voice,
        style=profile.aivis_style,
        speed=profile.speed,
        pitch=profile.pitch,
        volume=profile.volume,
        out_path="",
        fmt="",
    )
    return cache_key(probe)


def _runtime_engine_map():
    """Tests may inject fakes; real runs wrap aivis with start-on-demand."""
    if _engine_map_override is not None:
        return _engine_map_override

    def aivis_with_start(req, global_cfg):
        aivis_runtime.ensure_running(global_cfg)
        return generate_aivis(req, global_cfg)

    return {"aivis": aivis_with_start}


def _generate_to(text: str, profile, cfg, out_path: Path, sensitive: bool) -> str:
    global_cfg = cfg.global_
    use_cache = bool(global_cfg.cache.get("enabled", True)) and not sensitive
    cache = _cache(global_cfg) if use_cache else None
    if cache is not None:
        hit = cache.get(cache_key_from(text, profile))
        if hit is not None:
            out_path.write_bytes(hit.read_bytes())
            return "cache"
    result = generate_speech(
        text,
        profile,
        global_cfg,
        out_path=str(out_path),
        sensitive=sensitive,
        engine_map=_runtime_engine_map(),
    )
    if cache is not None and result.engine_used is not None:
        cache.put(cache_key_from(text, profile), out_path, sensitive=sensitive)
    return result.engine_used or "silence"


def _prepare(raw: str, profile_name: str, cfg):
    profile = profile_config(cfg, profile_name)
    verdict = judge_text(raw, manual_sensitive=profile.always_local)
    text, _selected = _speakable_text(raw, profile, cfg)
    return profile, verdict.sensitive, text


def cmd_generate(args) -> int:
    cfg = load_config()
    raw = Path(args.input).read_text(encoding="utf-8")
    profile, sensitive, text = _prepare(raw, args.profile, cfg)
    if parse_mode(profile.mode) is SpeakMode.OFF or not text:
        Path(args.output).write_bytes(silent_wav_bytes())
        return 0
    _generate_to(text, profile, cfg, Path(args.output), sensitive)
    return 0


def cmd_speak(args) -> int:
    from tts_hub.playback import play_audio

    cfg = load_config()
    raw = args.text_opt or args.text or sys.stdin.read()
    profile, sensitive, text = _prepare(raw, args.profile, cfg)
    if not text:
        print("nothing to speak (mode or empty selection)")
        return 0
    audio = _cache(cfg.global_).root / f"speak-{int(time.time() * 1000)}.mp3"
    try:
        used = _generate_to(text, profile, cfg, audio, sensitive)
        if used == "silence":
            print("all engines failed; skipped quietly")
            return 1
        play_audio(
            audio,
            home_dir=home(),
            volume_db=float(cfg.global_.playback.get("volume_db", -6))
            + args.volume_adjust_db,
            ffplay_path=cfg.global_.playback.get("ffplay_path", ""),
            urgent=args.urgent,
        )
    finally:
        audio.unlink(missing_ok=True)
    return 0


def cmd_stop(args) -> int:
    from tts_hub.playback import stop_current

    print("stopped" if stop_current(home()) else "nothing playing")
    return 0


def cmd_pause(args) -> int:
    from tts_hub.playback import pause_current

    print("paused" if pause_current(home()) else "nothing playing")
    return 0


def cmd_resume(args) -> int:
    from tts_hub.playback import resume_current

    print("resumed" if resume_current(home()) else "nothing paused")
    return 0


def cmd_status(args) -> int:
    cfg = load_config()
    from tts_hub.playback import read_state

    state = read_state(home())
    payload = {
        "home": str(home()),
        "global": cfg.global_.to_dict(),
        "profiles": {name: prof.to_dict() for name, prof in cfg.profiles.items()},
        "cache": _cache(cfg.global_).stats(),
        "playback": (state.to_dict() if state else None),
        "aivis_running": aivis_runtime.aivis_healthy(
            cfg.global_.aivis.get("base_url", "")
        ),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_voices(args) -> int:
    if args.engine == "edge":
        voices = list_edge_voices()
    else:
        voices = list_aivis_voices(load_config().global_)
    for entry in voices:
        print(entry)
    return 0


def list_edge_voices():
    try:
        import edge_tts
    except ImportError:
        return ["edge_tts is not installed in this interpreter"]
    import asyncio

    async def _collect():
        voices = await edge_tts.list_voices()
        return [v["ShortName"] for v in voices if v.get("Locale", "").startswith("ja")]

    return asyncio.run(_collect())


def list_aivis_voices(cfg):
    from tts_hub.engines import _aivis_get

    try:
        speakers = json.loads(_aivis_get(cfg.aivis.get("base_url", ""), "/speakers"))
    except Exception as exc:  # health: allow BLE001 -- CLI boundary: urllib raises several families; logged with traceback below
        # boundary: urllib raises several families (URLError, OSError, JSON errors)
        get_logger().warning("aivis voices listing failed", exc_info=True)
        return [f"aivis engine unreachable: {exc}"]
    out = []
    for speaker in speakers:
        for style in speaker.get("styles", []):
            style_id = style.get("styleId", style.get("id"))
            out.append(f"{speaker['name']} | style={style.get('name')} id={style_id}")
    return out


def cmd_sample(args) -> int:
    argv = [
        "speak",
        "--profile",
        args.profile,
        "--text",
        SAMPLE_SENTENCE,
        "--volume-adjust-db",
        "-6",
    ]
    if args.engine:
        argv += ["--engine", args.engine]
    return main(argv)


def cmd_mode(args) -> int:
    if args.mode_value is None:
        print(profile_config(load_config(), args.profile).mode)
        return 0
    save_profile(load_config(), args.profile, mode=parse_mode(args.mode_value).value)
    print(f"mode={args.mode_value.upper()} profile={args.profile}")
    return 0


def cmd_set(args) -> int:
    key, value = args.key, args.value
    parts = key.split(":")
    if len(parts) == 3 and parts[0] == "profile":
        _, name, field = parts
        save_profile(load_config(), name, **{field: _coerce(value)})
        print(f"{key}={value}")
        return 0
    if len(parts) == 3 and parts[0] == "global":
        _set_global(parts[1], parts[2], _coerce(value))
        print(f"{key}={value}")
        return 0
    print(
        "key must be profile:<name>:<field> or global:<section>:<field>",
        file=sys.stderr,
    )
    return 2


def _coerce(value: str):
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return {"true": True, "false": False}.get(value.lower(), value)


def _set_global(section: str, field: str, value) -> None:
    cfg = load_config()
    raw = cfg.global_.to_dict()
    if section == "-":
        raw[field] = value
    else:
        raw[section][field] = value
    _write_global(raw)


def _write_global(global_dict: dict) -> None:
    path = home() / "config.json"
    data = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file()
        else {"profiles": {}}
    )
    data["version"] = 1
    data["global"] = global_dict
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_aivis(args) -> int:
    cfg = load_config().global_
    if args.action == "start":
        ok = aivis_runtime.start_engine(cfg)
        print("started" if ok else "failed to start")
        return 0 if ok else 1
    print(
        "stopped" if aivis_runtime.stop_engine() else "engine not recorded as running"
    )
    return 0


def cmd_aivis_idle_stop(args) -> int:
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        if aivis_runtime.stop_if_idle():
            return 0
        time.sleep(30)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tts_hub", description="Hermes shared TTS hub"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    speak = sub.add_parser("speak", help="shape, synthesize and play text")
    speak.add_argument("text", nargs="?")
    speak.add_argument(
        "--text", dest="text_opt", default=None, help="text (same as the positional)"
    )
    speak.add_argument("--profile", default="default")
    speak.add_argument("--engine", help="override engine for this one call")
    speak.add_argument(
        "--urgent", action="store_true", help="interrupt current playback"
    )
    speak.add_argument("--volume-adjust-db", type=float, default=0.0)
    speak.set_defaults(func=cmd_speak)

    for name, func, help_text in (
        ("stop", cmd_stop, "stop current playback"),
        ("pause", cmd_pause, "pause current playback"),
        ("resume", cmd_resume, "resume paused playback"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.set_defaults(func=func)

    status = sub.add_parser("status", help="print config and runtime state")
    status.add_argument("--json", action="store_true", help="JSON output")
    status.set_defaults(func=cmd_status)

    voices = sub.add_parser("voices", help="list available voices")
    voices.add_argument("--engine", default="edge", choices=["edge", "aivis"])
    voices.set_defaults(func=cmd_voices)

    sample = sub.add_parser("sample", help="play a short fixed sample at low volume")
    sample.add_argument("--profile", default="default")
    sample.add_argument("--engine", default=None)
    sample.set_defaults(func=cmd_sample)

    mode = sub.add_parser("mode", help="get or set the speak mode of a profile")
    mode.add_argument("--profile", default="default")
    mode.add_argument("mode_value", nargs="?", default=None)
    mode.set_defaults(func=cmd_mode)

    set_cmd = sub.add_parser(
        "set", help="set profile:<name>:<field> or global:<section>:<field>"
    )
    set_cmd.add_argument("key")
    set_cmd.add_argument("value")
    set_cmd.set_defaults(func=cmd_set)

    generate = sub.add_parser(
        "generate", help="synthesize to a file (Hermes command-provider seam)"
    )
    generate.add_argument("--profile", default="default")
    generate.add_argument("--input", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--format", default="mp3")
    generate.set_defaults(func=cmd_generate)

    aivis = sub.add_parser("aivis", help="AivisSpeech Engine control")
    aivis.add_argument("action", choices=["start", "stop"])
    aivis.set_defaults(func=cmd_aivis)

    idle = sub.add_parser(
        "_aivis_idle_stop", help="internal: stop Aivis after idle window"
    )
    idle.set_defaults(func=cmd_aivis_idle_stop)
    return parser


def main(argv) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "engine", None):
        pass  # per-call engine override rides on profile in v1; flag reserved for sample
    return args.func(args)
