"""Build untrusted input plans in a per-notebook QuickJS process.

Only JSON crosses the process boundary. The worker has no host bindings;
process isolation contains engine failures but is not an OS sandbox.
"""

import json
import os
import subprocess
import sys
import threading
from functools import lru_cache
from importlib import metadata
from pathlib import Path


_STATE_BYTES = 16 * 1024
_RESULT_BYTES = 64 * 1024


def _engine_dir() -> Path | None:
    try:
        return Path(str(metadata.distribution("quickjs-ng").locate_file(""))).resolve()
    except metadata.PackageNotFoundError:
        return None


@lru_cache(maxsize=4)
def _can_start(engine: Path) -> bool:
    try:
        return evaluate("emit(1)", [], {}) == ([], {}, [1])
    except ValueError:
        return False


def available() -> bool:
    engine = _engine_dir()
    return engine is not None and _can_start(engine)


def _json(value: object, limit: int, name: str) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if len(text.encode("utf-8")) > limit:
            raise ValueError(f"{name} exceeds {limit} bytes")
        return text
    except (TypeError, RecursionError, UnicodeError) as exc:
        raise ValueError(f"{name} must be valid JSON") from exc


def _request(code: str | None, elements: list[dict], state: dict, windows: list[dict], target: dict | None,
             *, resume: bool = False) -> bytes:
    if not resume and (not isinstance(code, str) or not code.strip() or len(code.encode()) > 32 * 1024):
        raise ValueError("expected non-empty JavaScript up to 32 KiB")
    if not isinstance(state, dict):
        raise ValueError("state must be a JSON object")
    _json(state, _STATE_BYTES, "state")
    if not isinstance(elements, list) or not all(isinstance(row, dict) for row in elements):
        raise ValueError("expected a list of elements")
    if not isinstance(windows, list) or not all(isinstance(row, dict) for row in windows):
        raise ValueError("expected a list of windows")
    if target is not None and not isinstance(target, dict):
        raise ValueError("expected a window target or null")
    fields = ("index", "role", "label", "bounds", "center", "description", "value", "parent_index", "depth", "enabled")
    rows = [{k: row[k] for k in fields if k in row} for row in elements]
    payload = dict(code=code, elements=rows, state=state, windows=windows, target=target, resume=resume)
    return _json(payload, 1 << 20, "request").encode() + b"\n"


def _decode(raw: bytes) -> tuple[list[dict], dict, list, tuple[str, str] | None, bool, str | None]:
    try:
        result = json.loads(raw)
    except RecursionError as exc:
        raise ValueError("program result nested too deeply") from exc
    if isinstance(result, str):
        raise ValueError(result)
    if not isinstance(result, list) or len(result) != 6 or type(result[4]) is not bool:
        raise ValueError("invalid program result")
    steps, state, output, verify, pending, label = result
    if label is not None and not (pending and isinstance(label, str) and label.strip() and len(label) <= 120):
        raise ValueError("yield refresh needs a nonempty label of at most 120 characters")
    if not isinstance(steps, list) or len(steps) > 16 or not all(isinstance(x, dict) for x in steps):
        raise ValueError("expected at most 16 input objects")
    if not isinstance(state, dict) or not isinstance(output, list):
        raise ValueError("expected a JSON state object and output list")
    if verify is not None and not (
        isinstance(verify, list) and len(verify) == 2 and all(isinstance(v, str) for v in verify)
    ):
        raise ValueError("expected a verification pattern and flags")
    _json(state, _STATE_BYTES, "state")
    _json(result, _RESULT_BYTES, "program result")
    return steps, state, output, (verify[0], verify[1]) if verify else None, pending, label


def _start() -> subprocess.Popen:
    engine = _engine_dir()
    if not engine:
        raise ValueError("computer use programs require quickjs-ng")
    worker = Path(__file__).with_name("program_worker.py")
    return subprocess.Popen(
        [sys.executable, "-I", "-S", "-B", str(worker), str(engine)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env={k: os.environ[k] for k in ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR")
             if sys.platform == "win32" and k in os.environ},
    )


def _exchange(child: subprocess.Popen, request: bytes) -> bytes:
    # Cover blocked pipe writes and native code as well as JS execution.
    # Join before reusing the process so a late timer cannot kill the next cell.
    if child.stdin is None or child.stdout is None:
        raise ValueError("JavaScript worker pipes unavailable")
    timer = threading.Timer(2, child.kill)
    timer.start()
    try:
        child.stdin.write(request)
        child.stdin.flush()
        line = child.stdout.readline(_RESULT_BYTES + 1)
        if not line.endswith(b"\n"):
            raise ValueError("JavaScript worker failed or timed out")
        return line
    finally:
        timer.cancel()
        timer.join()


class Runtime:
    """One synchronous notebook. Errors/close reset JS locals, never replay code.

    Each call starts from the host's committed state, not the last proposed
    state. The host must validate all steps and perform any verification.
    """

    def __init__(self) -> None:
        self._child: subprocess.Popen | None = None
        self._lock = threading.RLock()
        self.verify_pattern: tuple[str, str] | None = None
        self.pending = False
        self.wait_label: str | None = None

    def close(self) -> None:
        with self._lock:
            self.verify_pattern = None
            self.pending = False
            self.wait_label = None
            if self._child is not None:
                child, self._child = self._child, None
                try:
                    with child:
                        child.kill()
                except BrokenPipeError:
                    # A dead worker may still have buffered stdin to flush.
                    pass

    def evaluate(
        self, code: str, elements: list[dict], state: dict, *, windows: list[dict], target: dict | None,
    ) -> tuple[list[dict], dict, list]:
        return self._advance(code, elements, state, windows, target, resume=False)

    def resume(
        self, elements: list[dict], state: dict, *, windows: list[dict], target: dict | None,
    ) -> tuple[list[dict], dict, list]:
        """Send fresh data, never source, to the suspended generator."""
        return self._advance(None, elements, state, windows, target, resume=True)

    def _advance(self, code, elements, state, windows, target, *, resume):
        with self._lock:
            self.verify_pattern = None
            try:
                if resume != self.pending:
                    raise ValueError("unexpected JavaScript continuation")
                request = _request(code, elements, state, windows, target, resume=resume)
                if self._child is None:
                    self._child = _start()
                raw = _exchange(self._child, request)
                steps, state, output, self.verify_pattern, self.pending, self.wait_label = _decode(raw)
                return steps, state, output
            except (OSError, ValueError) as exc:
                self.close()
                raise ValueError(f"{exc} (JavaScript notebook reset)") from exc
            except BaseException:
                # Cancellation must not leave a reply for a subsequent cell.
                self.close()
                raise


def evaluate(code: str, elements: list[dict], state: dict) -> tuple[list[dict], dict, list]:
    """One-shot compatibility API: only the supplied JSON state survives."""
    runtime = Runtime()
    try:
        result = runtime.evaluate(code, elements, state, windows=[], target=None)
        if runtime.pending:
            raise ValueError("live programs require a desktop session")
        return result
    finally:
        runtime.close()
