"""Build an untrusted run_steps plan, never execute it. Only JSON crosses calls.

A disposable interpreter contains native engine failures and enforces a wall
clock deadline. It is not an OS sandbox. No host bindings enter the JS context.
"""

import json
import os
import subprocess
import sys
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


# Indirect eval runs as a global script, outside the closure holding the queue.
_PLAN = r"""
(({code, elements, state}) => {
    const steps = [], output = [], stringify = JSON.stringify;
    delete globalThis.request;
    const finite = Number.isFinite;
    const step = value => { steps.push(value); };
    const jsonOnly = (_, value) => {
        if (typeof value === 'number' && !finite(value) ||
            typeof value === 'undefined' || typeof value === 'function' ||
            typeof value === 'symbol' || typeof value?.then === 'function')
            throw Error('expected JSON values');
        return value;
    };
    Object.assign(globalThis, {
        elements, state, step,
        find: text => elements.filter(e =>
            `${e.role} ${e.label}`.toLowerCase().includes(text.toLowerCase())),
        emit: value => { output.push(value); },
        click: (x,y) => step({action:'click', coordinate:[x,y]}),
        press: element => step({action:'click', element}),
        key: keys => step({action:'key', keys}),
        type: text => step({action:'type', text}),
        drag: (x,y,x2,y2) => step({action:'drag', from_coordinate:[x,y], to_coordinate:[x2,y2]}),
        scroll: (direction, amount=1) => step({action:'scroll', direction, amount}),
    });
    // A discarded rejection need not enqueue a job. Ask the parser to
    // reject the reserved token (but allow it in comments and literals)
    // using an invalid token in a compile-only copy. Block generated code.
    if (/\basync\b/.test(code)) {
        try { new Function(code.replace(/\basync\b/g, '@')); }
        catch { throw Error('async programs are not supported'); }
    }
    const run = eval;
    delete globalThis.eval;
    delete Function.prototype.constructor;
    delete (function*(){}).constructor.prototype.constructor;
    delete globalThis.Function;
    delete globalThis.Promise;
    delete globalThis.AsyncDisposableStack;
    delete Array.fromAsync;
    const result = run(code);
    if (typeof result?.then === 'function') throw Error('async programs are not supported');
    return stringify([steps, globalThis.state, output], jsonOnly);
})(request)
"""


def _worker() -> None:
    # -I -S excludes site hooks, PYTHONPATH and the working directory. Allow
    # only the optional engine's install directory alongside the stdlib.
    sys.path.append(sys.argv[1])
    import quickjs  # health: allow PLC0415 -- only the disposable worker loads the optional native engine

    ctx = quickjs.Context()
    ctx.set_memory_limit(16 << 20)
    ctx.set_max_stack_size(512 << 10)
    ctx.set_time_limit(0.5)
    try:
        ctx.set("request", ctx.parse_json(sys.stdin.buffer.read().decode("utf-8")))
        result = ctx.eval(_PLAN)
        if ctx.execute_pending_job():
            raise ValueError("async programs are not supported")
        raw = result.encode("utf-8")
        if len(raw) > _RESULT_BYTES:
            raise ValueError("program result exceeds 64 KiB")
        sys.stdout.buffer.write(raw)
    except (quickjs.JSException, ValueError) as exc:
        sys.stdout.buffer.write(str(exc)[:512].encode("utf-8", "replace"))
        sys.exit(1)


def _json(value: object, limit: int, name: str) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if len(text.encode("utf-8")) > limit:
            raise ValueError(f"{name} exceeds {limit} bytes")
        return text
    except (TypeError, RecursionError, UnicodeError) as exc:
        raise ValueError(f"{name} must be valid JSON") from exc


def _request(code: str, elements: list[dict], state: dict) -> bytes:
    if not isinstance(code, str) or not code.strip() or len(code.encode()) > 32 * 1024:
        raise ValueError("expected non-empty JavaScript up to 32 KiB")
    if not isinstance(state, dict):
        raise ValueError("state must be a JSON object")
    _json(state, _STATE_BYTES, "state")
    if not isinstance(elements, list) or not all(isinstance(row, dict) for row in elements):
        raise ValueError("expected a list of elements")
    rows = [{k: row.get(k) for k in ("index", "role", "label")} for row in elements]
    return _json(dict(code=code, elements=rows, state=state), 1 << 20, "request").encode()


def _decode(raw: bytes) -> tuple[list[dict], dict, list]:
    try:
        result = json.loads(raw)
    except RecursionError as exc:
        raise ValueError("program result nested too deeply") from exc
    if not isinstance(result, list) or len(result) != 3:
        raise ValueError("invalid program result")
    steps, state, output = result
    if not isinstance(steps, list) or len(steps) > 16 or not all(isinstance(x, dict) for x in steps):
        raise ValueError("expected at most 16 input objects")
    if not isinstance(state, dict) or not isinstance(output, list):
        raise ValueError("expected a JSON state object and output list")
    _json(state, _STATE_BYTES, "state")
    _json(result, _RESULT_BYTES, "program result")
    return steps, state, output


def evaluate(code: str, elements: list[dict], state: dict) -> tuple[list[dict], dict, list]:
    """Return steps, next state and emitted values. Caller must validate steps."""
    engine = _engine_dir()
    if not engine:
        raise ValueError("computer use programs require quickjs-ng")
    request = _request(code, elements, state)
    try:
        child = subprocess.run(
            [sys.executable, "-I", "-S", "-B", __file__, str(engine)],
            input=request,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={k: os.environ[k] for k in ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR")
                 if sys.platform == "win32" and k in os.environ},
            check=False,
            timeout=2,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("JavaScript program timed out") from exc
    except OSError as exc:
        raise ValueError("could not launch JavaScript worker") from exc
    if child.returncode:
        raise ValueError(child.stdout.decode("utf-8", "replace") or "JavaScript worker failed")
    return _decode(child.stdout)


if __name__ == "__main__":
    _worker()