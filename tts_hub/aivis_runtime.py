"""AivisSpeech Engine lifecycle: start on demand, stop when idle. 127.0.0.1 only, CPU only.

The engine binary is never launched with GPU flags (ComfyUI owns the GPU on this machine).
Its pid is recorded in ``aivis_state.json``; stopping verifies the process image name.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

from tts_hub.config import GlobalConfig, home
from tts_hub.errors import get_logger

STATE_FILENAME = "aivis_state.json"
_VERSION_TIMEOUT = 3.0


@dataclasses.dataclass(frozen=True)
class AivisState:
    pid: int
    started_unix: float
    last_used_unix: float


def aivis_healthy(base_url: str) -> bool:
    try:
        request = urllib.request.Request(base_url.rstrip("/") + "/version")
        with urllib.request.urlopen(request, timeout=_VERSION_TIMEOUT) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def read_state() -> Optional[AivisState]:
    path = Path(home()) / STATE_FILENAME
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return AivisState(
            pid=int(raw["pid"]),
            started_unix=float(raw["started_unix"]),
            last_used_unix=float(raw["last_used_unix"]),
        )
    except (json.JSONDecodeError, KeyError, ValueError):
        return None


def write_state(state: AivisState) -> None:
    path = Path(home()) / STATE_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dataclasses.asdict(state)), encoding="utf-8")
    os.replace(tmp, path)


def clear_state() -> None:
    (Path(home()) / STATE_FILENAME).unlink(missing_ok=True)


def _port_of(base_url: str) -> str:
    parsed = urllib.parse.urlparse(base_url)
    return str(parsed.port or 10101)


def _image_name(pid: int) -> Optional[str]:
    from tts_hub.playback import process_image_name

    return process_image_name(pid)


def start_engine(cfg: GlobalConfig) -> bool:
    """Launch run.exe detached (CPU only) and wait for /version. True when healthy after."""
    logger = get_logger()
    base_url = cfg.aivis.get("base_url", "http://127.0.0.1:10101")
    if aivis_healthy(base_url):
        return True
    engine_path = cfg.aivis.get("engine_path", "")
    if not engine_path or not Path(engine_path).is_file():
        logger.error("aivis engine_path not configured or missing")
        return False
    args = [str(engine_path), "--host", "127.0.0.1", "--port", _port_of(base_url)]
    threads = int(cfg.aivis.get("cpu_num_threads", 4))
    if threads:
        args += ["--cpu_num_threads", str(threads)]
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NO_WINDOW", 0
        )
    child = subprocess.Popen(
        args,
        cwd=str(Path(engine_path).parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    write_state(
        AivisState(pid=child.pid, started_unix=time.time(), last_used_unix=time.time())
    )
    timeout = float(cfg.aivis.get("start_timeout_seconds", 240))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if aivis_healthy(base_url):
            logger.info("aivis engine started pid=%d", child.pid)
            return True
        time.sleep(1.0)
    logger.error("aivis engine did not become healthy within %gs", timeout)
    return False


def ensure_running(cfg: GlobalConfig) -> bool:
    base_url = cfg.aivis.get("base_url", "http://127.0.0.1:10101")
    if aivis_healthy(base_url):
        state = read_state()
        if state is None:
            write_state(
                AivisState(pid=0, started_unix=time.time(), last_used_unix=time.time())
            )
        return True
    return start_engine(cfg)


def touch_last_used() -> None:
    state = read_state()
    if state is not None:
        write_state(dataclasses.replace(state, last_used_unix=time.time()))


def stop_engine() -> bool:
    """Stop the recorded engine process (image-name verified). True when killed."""
    state = read_state()
    if state is None or state.pid <= 0:
        return False
    name = _image_name(state.pid)
    if not name or "run" not in name.lower():
        clear_state()
        return False
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/PID", str(state.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
        )
    else:
        import signal

        os.kill(state.pid, signal.SIGKILL)
    clear_state()
    return True


def stop_if_idle() -> bool:
    """Stop the engine when it has been idle past the configured window (call lazily)."""
    from tts_hub.config import load_config

    cfg = load_config().global_
    state = read_state()
    idle_seconds = float(cfg.aivis.get("idle_stop_seconds", 300))
    if state is None or idle_seconds <= 0:
        return False
    if time.time() - state.last_used_unix < idle_seconds:
        return False
    return stop_engine()


def schedule_idle_stop(cfg: GlobalConfig) -> None:
    """Detached one-shot that stops the engine after the idle window (short-lived process)."""
    idle = float(cfg.aivis.get("idle_stop_seconds", 300))
    if idle <= 0:
        return
    launcher = Path(sys.argv[0]).resolve()
    creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
        subprocess, "CREATE_NO_WINDOW", 0
    )
    subprocess.Popen(
        [sys.executable, str(launcher), "_aivis_idle_stop"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
