"""TinyASR: the default on-device speech-to-text engine.

The engine is ``hermes-asr`` (https://github.com/NousResearch/hermes-asr), one small static program PM
installs like ripgrep. It runs once per clip: a crash in native code cannot take the gateway down, and no
model stays in memory between clips. A model covers one language or a few, so a clip is first passed to a
small language detector and only the pack that language needs is downloaded (~35 MB, once per machine).

Which language a clip is in:

- a language the user set (``stt.local.language``, or a ``stt.language`` other than the shipped ``en``) is used as is;
- a short clip carries too little to tell 60 languages apart, so it is judged only among the languages this
  user is known to use: English, the interface and system language, and the last three a longer clip was clearly in;
- a clip that comes back empty is tried once more in the user's own language: noisy speech is sometimes
  detected, confidently, as a language it is not.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from hermes_cli._subprocess_compat import windows_hide_flags
from hermes_constants import get_default_hermes_root, get_hermes_home
from speech.transcription import languages
from speech.transcription.audio import _find_binary, _find_ffmpeg_binary, _run_quiet
from speech.transcription.languages import language_code
from speech.transcription.settings import (
    LOCAL_STT_LANGUAGE_ENV, TINYASR_MODEL, _error_result, _get_stt_section, _ok_result, _process_error_detail)
from speech.transcription.tinyasr_models import FILES, PACK_OF, REVISION

logger = logging.getLogger("speech.transcription.transcriber")

ENGINE = "hermes-asr"
_VAD, _LID = "silero_vad.onnx", "tinylid.bin"
_RATE = 16000
# Seconds of speech below which a clip is judged only among the user's known languages.
_SHORT_SPEECH_S = 3.0
# How sure of another language the detector must be on such a clip when only English is known. On recordings cut
# to 1-3 s, about 0.5% of English passed this as something else; unsure answers were wrong far more often.
_SHORT_P = 0.7
# A clip has to be this long and this clearly in a language before it counts as one the user speaks.
_LEARN_SPEECH_S, _LEARN_P = 5.0, 0.9
_MAX_LEARNED = 3
# Codes the detector may not answer with: spelling or regional variants of another listed code.
_VARIANTS = frozenset({"zh-Hant", "sr_latn", "hi-Deva", "mr-Deva", "ja-Hira", "ja-Kana", "uz-Latin-Russian",
                       "uz-Cyrl", "no-Nynorsk"})

_download_lock = threading.Lock()
_downloads_off: ContextVar[bool] = ContextVar("tinyasr_downloads_off", default=False)


class NotDownloaded(RuntimeError):
    """A clip needs a file this caller may not download."""


@contextmanager
def downloads_off() -> Iterator[None]:
    """Use only what is on disk: for live previews and fallbacks, which must not wait on a download."""
    token = _downloads_off.set(True)
    try:
        yield
    finally:
        _downloads_off.reset(token)


# ---- Languages ----------------------------------------------------------
def pinned_language(stt_config: dict[str, Any]) -> Optional[str]:
    """:func:`languages.pinned_language` with this profile's ``HERMES_LOCAL_STT_LANGUAGE``."""
    return languages.pinned_language(stt_config, os.getenv(LOCAL_STT_LANGUAGE_ENV) or "")


def covers(stt_config: dict[str, Any], language: Optional[str] = None) -> bool:
    """Can TinyASR write every language this user (or *language*, a hook's override) set? True when none is set."""
    pinned = language if language and language.casefold() != "auto" else pinned_language(stt_config)
    return all(map(language_code, languages.language_codes(pinned)))


def _named_languages(hint: Optional[str]) -> list[str]:
    """TinyASR's codes for the languages in *hint*, none when it should detect any."""
    return list(dict.fromkeys(code for part in languages.language_codes(hint) if (code := language_code(part))))


@lru_cache(maxsize=1)
def _system_language() -> str:
    """The OS language tag, or "": on Linux the session's, which can differ from the machine's."""
    from hermes_platform.host.summary import system_locale
    session = next((v for v in map(os.environ.get, ("LC_ALL", "LC_MESSAGES", "LANG")) if v), "")
    return (session if sys.platform not in ("win32", "darwin") and language_code(session) else "") or system_locale()


def _learned_path() -> Path:
    return get_hermes_home() / "cache" / "speech-languages.json"


def _learned() -> list[str]:
    try:
        found = json.loads(_learned_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    return [code for code in found if code in PACK_OF] if isinstance(found, list) else []


def _learn(code: str) -> None:
    """Remember *code* as the language spoken last; the oldest one falls off the short list."""
    known = _learned()
    if known[-1:] == [code]:
        return
    path = _learned_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([*(c for c in known if c != code), code][-_MAX_LEARNED:]), encoding="utf-8")
    except OSError as exc:
        logger.debug("could not record the spoken language %s: %s", code, exc)


def _home_language() -> str:
    """The user's own language: the interface's when they chose one, else the system's, else English."""
    from agent.i18n import get_language
    interface = language_code(get_language())
    if interface not in (None, "en"):
        return interface
    system = language_code(_system_language()) or "en"
    return "ar" if system.startswith("ar-") else system  # a region says where, not which dialect to write


def _known_languages() -> list[str]:
    return list(dict.fromkeys(["en", _home_language(), *_learned()]))


def _detectable() -> list[str]:
    home = _home_language()
    codes = [code for code in PACK_OF if code not in _VARIANTS and not code.startswith("ar-")]
    return [home if home == "zh-Hant" and code == "zh-Hans" else code for code in codes]


# ---- Engine and models --------------------------------------------------
def engine_path() -> Optional[Path]:
    """The installed engine, or None. Passive: never installs."""
    import pm
    installed = pm.installed_package(ENGINE, allow_outdated=True)
    if installed is not None and installed.binary is not None:
        return installed.binary
    found = _find_binary(ENGINE)  # a Nix package puts its pinned tools on PATH
    return Path(found) if found else None


def installable() -> bool:
    from pm.install import lazy_installs_allowed
    from pm.registry import get_package
    from pm.store import current_target
    return get_package(ENGINE).missing_reason(current_target()) is None and lazy_installs_allowed()


def ensure_engine(*, explicit: bool = False) -> Path:
    found = engine_path()
    if found is None:
        import pm
        pm.ensure(ENGINE, explicit=explicit)
        found = engine_path()
    if found is None:
        raise RuntimeError("the speech engine installed but could not be found; restart Hermes")
    return found


def models_dir() -> Path:
    """Shared by every profile on the machine: the files are read-only and identical for all of them."""
    return get_default_hermes_root() / "models" / "speech"


def _sources(name: str, dest: Path):
    from pm.downloader import Source
    hub = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    return Source(f"{hub}/TelegramMessenger/TinyASR/resolve/{REVISION}/models/{name}", dest, FILES[name][0],
                  fallbacks=(f"https://github.com/NousResearch/hermes-asr/releases/download/models-{REVISION[:8]}/{name}",))


def ensure_models(*names: str, download: bool = True) -> bool:
    """Have the unpacked model files *names* on disk; False when one is missing and *download* is off."""
    folder = models_dir()
    if all((folder / name).is_file() for name in names):
        return True
    if not download:
        return False
    with _download_lock:
        missing = [name for name in names if not (folder / name).is_file()]
        if not missing:
            return True
        from pm.downloader import Download
        folder.mkdir(parents=True, exist_ok=True)
        size = sum(FILES[name + ".gz"][1] for name in missing) / 1e6
        logger.info("Downloading speech models (%.0f MB, once): %s", size, ", ".join(missing))
        packed = [folder / (name + ".gz") for name in missing]
        # PM owns resuming, cross-process locking and the checksum of each archive.
        Download([_sources(path.name, path) for path in packed], partials_dir=folder / "partials").run()
        for path in packed:
            _unpack(path, path.with_suffix(""))
    return True


def _unpack(packed: Path, target: Path) -> None:
    """Publish the unpacked file whole, so its presence proves it is complete."""
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=target.name, suffix=".part")
    try:
        with os.fdopen(handle, "wb") as out, gzip.open(packed, "rb") as source:
            shutil.copyfileobj(source, out, 1 << 20)
        os.replace(name, target)
    except OSError:
        Path(name).unlink(missing_ok=True)
        if not target.is_file():  # another process may have published it first (and Windows may hold it open)
            raise
    with suppress(OSError):  # Windows: another process may still be reading it
        packed.unlink(missing_ok=True)


def warm(stt_config: dict[str, Any], *, explicit: bool = False) -> str:
    """Fetch what the next clip is likely to need; ``"cached"`` when it was all there. *explicit*: the user
    asked for this install, so the lazy-install policy does not apply."""
    codes = _named_languages(pinned_language(stt_config)) or [_home_language()]
    files = (_LID, _VAD, *dict.fromkeys(map(_pack_file, codes)))
    ready = engine_path() is not None and ensure_models(*files, download=False)
    ensure_engine(explicit=explicit)
    ensure_models(*files)
    return "cached" if ready else "loaded"


def _pack_file(code: str) -> str:
    return PACK_OF[code] + ".tzf"


# ---- Transcription ------------------------------------------------------
def _ffmpeg(*, download: bool = True) -> str:
    """ffmpeg from PATH, or PM's copy: a process started outside the ``hermes`` launcher lacks PM's tools on PATH.
    PM installs a missing one only when *download* is on."""
    if found := _find_ffmpeg_binary():
        return found
    import pm
    installed = pm.installed_package("ffmpeg", allow_outdated=True)
    if download and (installed is None or installed.binary is None):
        pm.ensure("ffmpeg")
        installed = pm.installed_package("ffmpeg", allow_outdated=True)
    if installed is None or installed.binary is None:
        raise RuntimeError("ffmpeg is needed to read this audio and was not found; run `hermes pm install ffmpeg`")
    return str(installed.binary)


def _decode(file_path: str, out: Path, *, download: bool = True, timeout: float = 900) -> float:
    """Write *file_path* as 16 kHz mono s16le PCM; its length in seconds."""
    try:
        with wave.open(file_path, "rb") as clip:
            if (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (_RATE, 1, 2):
                with out.open("wb") as pcm:
                    while chunk := clip.readframes(_RATE * 60):
                        pcm.write(chunk)
                return out.stat().st_size / (2 * _RATE)
    except (wave.Error, EOFError):
        pass  # not a plain PCM WAV
    ffmpeg = _ffmpeg(download=download)
    try:
        _run_quiet([ffmpeg, "-nostdin", "-v", "error", "-y", "-i", file_path, "-vn", "-ac", "1", "-ar", str(_RATE),
                    "-f", "s16le", str(out)], timeout=timeout)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"could not read the audio: {_process_error_detail(exc)[-300:]}") from exc
    return out.stat().st_size / (2 * _RATE)


def _run(engine: Path, pcm: Path, seconds: float, *args: str, timeout: Optional[float] = None) -> dict[str, Any]:
    from terminal_backends.local import hermes_subprocess_env
    with pcm.open("rb") as audio:
        done = subprocess.run(
            [str(engine), *args, "--threads", str(min(4, os.cpu_count() or 1))], stdin=audio, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=120 + 5 * seconds if timeout is None else timeout, check=False,
            env=hermes_subprocess_env(inherit_credentials=False), creationflags=windows_hide_flags())
    if done.returncode != 0:
        detail = done.stderr.strip()[-300:] or f"it stopped with code {done.returncode}"
        raise RuntimeError(f"the speech engine failed: {detail}")
    return json.loads(done.stdout)


def _choose_language(engine: Path, pcm: Path, seconds: float, named: list[str]) -> tuple[str, Optional[float], bool]:
    """(language, the detector's probability for it or None when it did not choose, whether to remember it).
    Only *named* languages are considered when the user set some."""
    def detect(candidates: list[str]) -> dict[str, Any]:
        return _run(engine, pcm, min(seconds, 30), "detect", "--lid", str(models_dir() / _LID),
                    "--vad", str(models_dir() / _VAD), "--candidates", ",".join(candidates))
    found = detect(named or _detectable())
    speech = float(found.get("speech") or 0)
    if speech < _SHORT_SPEECH_S and not named:
        known = _known_languages()
        if len(known) > 1:
            found = detect(known)
        elif not found["language"] or found["p"] < _SHORT_P:
            return known[0], None, False
    if not found["language"]:
        return _fallback_language(named), None, False
    return found["language"], found["p"], not named and speech >= _LEARN_SPEECH_S and found["p"] >= _LEARN_P


def _fallback_language(named: list[str]) -> str:
    home = _home_language()
    return home if not named or home in named else named[0]


def transcribe(file_path: str, stt_config: dict[str, Any], *, language: Optional[str] = None,
               prompt: Optional[str] = None, download: bool = True) -> dict[str, Any]:
    """Transcribe one clip. *language* overrides the configured one; *download* off uses only what is on disk."""
    started = time.monotonic()
    download = download and not _downloads_off.get()
    try:
        engine = ensure_engine() if download else engine_path()
        if engine is None or not ensure_models(_LID, _VAD, download=download):
            return _error_result("TinyASR is not set up on this machine yet.", provider="local")
        named = _named_languages(language or pinned_language(stt_config))
        fixed = named[0] if len(named) == 1 else None
        hint = _get_stt_section(stt_config, "local").get("initial_prompt")
        prompt = prompt or (hint if isinstance(hint, str) and hint.strip() else None)

        with tempfile.TemporaryDirectory(prefix="hermes-asr-", ignore_cleanup_errors=True) as work:
            pcm = Path(work) / "audio.pcm"
            seconds = _decode(file_path, pcm, download=download)

            def write(code: str) -> str:
                if not ensure_models(_pack_file(code), download=download):
                    raise NotDownloaded(f"the speech model for {code!r} is not downloaded")
                context = ("--context", prompt) if prompt else ()
                return _run(engine, pcm, seconds, "transcribe", "--model", str(models_dir() / _pack_file(code)),
                            "--vad", str(models_dir() / _VAD), "--language", code, *context)["text"].strip()

            code, probability, clear = (fixed, None, False) if fixed else _choose_language(
                engine, pcm, seconds, named)
            text = write(code)
            if not text and not fixed and code != (fallback := _fallback_language(named)):
                code, probability, clear = fallback, None, False
                text = write(code)
            if text and clear:
                _learn(code)
        logger.info("Transcribed %s via %s (lang=%s, %.1fs audio in %.2fs)", Path(file_path).name, TINYASR_MODEL,
                    code, seconds, time.monotonic() - started)
        return {**_ok_result(text, "local", language=code, language_probability=probability), "model": TINYASR_MODEL}
    except NotDownloaded as exc:
        return _error_result(f"Local transcription skipped: {exc}", provider="local")
    except subprocess.TimeoutExpired:
        return _error_result("Local transcription timed out.", provider="local")
    except Exception as exc:  # health: allow BLE001 -- every failure is reported to the user, not raised
        logger.error("Local transcription failed: %s", exc, exc_info=True)
        return _error_result(f"Local transcription failed: {getattr(exc, 'cause', None) or exc}", provider="local")
