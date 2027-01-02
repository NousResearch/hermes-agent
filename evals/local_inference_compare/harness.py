#!/usr/bin/env python3
"""Matched, opt-in comparison of local OpenAI-compatible inference servers.

Compare two or more local backends (say, Hermes' managed llama-server and an
MLX server you started yourself) on the SAME machine, model, quantization,
sampling settings and case set. For every request it records time to first
token, total time, the server process's peak resident memory (when a PID is
given and proven to own the loopback listener behind ``base_url``), and
whether the answer passed the case's check (vision keyword, exact
tool call, text keyword). Every failure is kept in the results file.

Nothing is sent unless you pass ``--run``: without it the spec is only
validated and the plan printed. Endpoints must be loopback hosts, requests
ignore proxies and refuse redirects, so the harness can never reach a paid or
remote API. It never edits Hermes config;
the report's verdict keeps existing defaults unless the evidence clears every
bar, and even then it only says so.

Usage:
  python -m evals.local_inference_compare.harness plan spec.json
  python -m evals.local_inference_compare.harness run spec.json --run --out results.json
  python -m evals.local_inference_compare.harness report results.json [more.json ...]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import ipaddress
import json
import math
import os
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import psutil

from hermes_platform.host import facts as host_facts

SCHEMA_VERSION = 10
CASE_KINDS = ("text", "vision", "tool")
# Keys every backend must agree on for the comparison to be "matched".
MATCHED_KEYS = ("hardware", "model", "settings")
REQUIRED_HARDWARE = ("chip", "memory_gb")
REQUIRED_MODEL = ("family", "quantization")
REQUIRED_SETTINGS = ("temperature", "max_tokens", "context_tokens")
# Settings sent with every request. Anything else in ``settings`` is refused, so a
# "matched" value can never be silently ignored.
SAMPLING_SETTINGS = ("temperature", "max_tokens", "seed", "top_p", "top_k", "min_p")
ALLOWED_SETTINGS = (*SAMPLING_SETTINGS, "context_tokens")
# A candidate must beat the baseline's warm TTFT median by this fraction.
MIN_SPEEDUP = 0.10


class InvalidComparison(ValueError):
    """The spec or results cannot support a like-for-like comparison."""


@dataclass(frozen=True)
class Case:
    """One parsed, validated case."""

    id: str
    kind: str
    prompt: str
    expect_any: tuple[str, ...] = ()
    image_path: str = ""
    tool: Any = None
    expect_tool: str = ""
    expect_args: Any = None


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _fingerprint(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _is_loopback(base_url: str) -> bool:
    if not _nonempty_str(base_url):
        return False
    try:
        url = urllib.parse.urlsplit(base_url)
        if url.scheme not in ("http", "https") or url.username is not None or url.port == 0:
            return False
        host = url.hostname or ""
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _endpoint(base_url: str) -> tuple[str, int]:
    url = urllib.parse.urlsplit(base_url)
    return url.hostname or "", url.port or (443 if url.scheme == "https" else 80)


def _backend_view(spec: dict, backend: dict) -> dict:
    """The matched keys as this backend sees them (its overrides win)."""
    return {key: backend.get(key, spec.get(key)) for key in MATCHED_KEYS}


def _check_required(view: dict, name: str) -> list[str]:
    errors = []
    for key, required in (("hardware", REQUIRED_HARDWARE), ("model", REQUIRED_MODEL), ("settings", REQUIRED_SETTINGS)):
        section = view.get(key)
        if not isinstance(section, dict):
            errors.append(f"{name}: '{key}' must be an object")
            continue
        for field in required:
            value = section.get(field)
            if key == "model" or field == "chip":
                valid = _nonempty_str(value)
            elif field == "memory_gb":
                valid = _positive(value)
            elif field == "temperature":
                valid = value is not None
            else:
                valid = _int_at_least(value, 1)
            if not valid:
                errors.append(f"{name}: '{key}.{field}' is required and must have a valid value")
    settings = view.get("settings")
    if isinstance(settings, dict):
        unknown = sorted(set(settings) - set(ALLOWED_SETTINGS))
        if unknown:
            errors.append(f"{name}: unsupported settings {unknown} (supported: {list(ALLOWED_SETTINGS)})")
        for field, value in settings.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                errors.append(f"{name}: 'settings.{field}' must be a number")
    return errors


def parse_case(case: Any, index: int) -> Case:
    """Parse one spec case into a frozen ``Case`` or raise InvalidComparison."""
    if not isinstance(case, dict) or not _nonempty_str(case.get("id")):
        raise InvalidComparison(f"case #{index}: needs an 'id'")
    cid, kind = case["id"], case.get("kind")
    if kind not in CASE_KINDS:
        raise InvalidComparison(f"case {cid}: kind must be one of {CASE_KINDS}")
    errors = [] if _nonempty_str(case.get("prompt")) else [f"case {cid}: 'prompt' must be a non-empty string"]
    expect_any = case.get("expect_any")
    if kind == "vision" and not _nonempty_str(case.get("image_path")):
        errors.append(f"case {cid}: vision cases need 'image_path'")
    if kind == "tool":
        tool = case.get("tool")
        if not (isinstance(tool, dict) and _nonempty_str(tool.get("name")) and _nonempty_str(case.get("expect_tool"))):
            errors.append(f"case {cid}: tool cases need a 'tool' object with a 'name' and 'expect_tool'")
        if case.get("expect_args") is not None and not isinstance(case.get("expect_args"), dict):
            errors.append(f"case {cid}: 'expect_args' must be an object")
    elif not (isinstance(expect_any, list) and expect_any and all(_nonempty_str(w) for w in expect_any)):
        errors.append(f"case {cid}: 'expect_any' must be a non-empty list of non-empty keywords")
    if errors:
        raise InvalidComparison("; ".join(errors))
    return Case(id=cid, kind=kind, prompt=case["prompt"],
                expect_any=tuple(expect_any) if kind != "tool" else (),
                image_path=case.get("image_path") or "", tool=case.get("tool"),
                expect_tool=case.get("expect_tool") or "", expect_args=case.get("expect_args") or {})


def _check_case(case: Any, index: int) -> list[str]:
    try:
        parse_case(case, index)
    except InvalidComparison as exc:
        return [str(exc)]
    return []


def _int_at_least(value: Any, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _api_key(backend: dict) -> str | None:
    """Resolve only an explicit reference. Never put the value on the backend or in diagnostics."""
    if "api_key_env" not in backend:
        return None
    ref = backend["api_key_env"]
    name = backend.get("name", "?")
    if not isinstance(ref, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ref):
        raise InvalidComparison(f"{name}: 'api_key_env' must be an environment variable name")
    key = os.environ.get(ref)
    if not key:
        raise InvalidComparison(f"{name}: 'api_key_env' variable {ref} is missing or empty")
    if not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", key):  # RFC 6750 §2.1 bearer token
        raise InvalidComparison(f"{name}: 'api_key_env' must point to a valid bearer token")
    return key


def _restart_errors(backend: dict, name: str) -> list[str]:
    errors = []
    argv = backend.get("restart_argv")
    if argv is not None and not (isinstance(argv, list) and argv and all(isinstance(a, str) for a in argv)):
        errors.append(f"{name}: 'restart_argv' must be a non-empty list of strings")
    if argv and not _nonempty_str(backend.get("server_pid_file")):
        errors.append(f"{name}: 'restart_argv' replaces the process, so give 'server_pid_file' (not a fixed "
                      "'server_pid'); it proves each restart started a new process")
    return errors


def validate_spec(spec: dict) -> None:
    """Raise InvalidComparison listing every reason the spec is not a matched comparison."""
    errors: list[str] = []
    if not isinstance(spec, dict):
        raise InvalidComparison("spec must be a JSON object")
    backends = spec.get("backends") or []
    if not isinstance(backends, list) or not all(isinstance(b, dict) for b in backends):
        raise InvalidComparison("'backends' must be a list of objects")
    if len(backends) < 2:
        errors.append("need at least two backends to compare")
    names = [b.get("name") for b in backends]
    if not all(_nonempty_str(n) for n in names) or len(set(names)) != len(names):
        errors.append("every backend needs a unique 'name'")
    views = []
    endpoints = set()
    for backend in backends:
        name = backend.get("name") or "?"
        if not _nonempty_str(backend.get("base_url")) or not _nonempty_str(backend.get("model_id")):
            errors.append(f"{name}: 'base_url' and 'model_id' are required")
        elif not _is_loopback(backend["base_url"]):
            errors.append(f"{name}: base_url must be a loopback host (127.0.0.1, ::1, localhost)")
        else:
            endpoint = _endpoint(backend["base_url"])
            if endpoint in endpoints:
                errors.append("backends must use distinct server endpoints")
            endpoints.add(endpoint)
        try:
            _api_key(backend)  # preflight all backends before the first request or restart
        except InvalidComparison as exc:
            errors.append(str(exc))
        errors.extend(_restart_errors(backend, name))
        view = _backend_view(spec, backend)
        errors.extend(_check_required(view, name))
        views.append((name, view))
    baseline = spec.get("baseline")
    if baseline is not None and baseline not in names:
        errors.append(f"baseline {baseline!r} is not one of the backends")
    for key in MATCHED_KEYS:
        prints = {name: _fingerprint(view.get(key)) for name, view in views}
        if len(set(prints.values())) > 1:
            errors.append(f"backends differ on '{key}': {', '.join(sorted(prints))} are not matched")
    cases = spec.get("cases") or []
    if not isinstance(cases, list) or not cases:
        errors.append("need at least one case")
        cases = []
    ids = [c.get("id") for c in cases if isinstance(c, dict)]
    if not all(_nonempty_str(i) for i in ids) or len(set(ids)) != len(ids):
        errors.append("case ids must be unique")
    for index, case in enumerate(cases):
        errors.extend(_check_case(case, index))
    raw_runs = spec.get("runs")
    runs: dict = raw_runs if isinstance(raw_runs, dict) else {}
    if not (_int_at_least(runs.get("cold"), 1) and _int_at_least(runs.get("warm"), 2)):
        errors.append("runs must include at least 1 cold and 2 warm repetitions")
    if len({bool(b.get("restart_argv")) for b in backends}) > 1:
        errors.append("either every backend or none sets 'restart_argv'; mixed cold protocols are not comparable")
    if _int_at_least(runs.get("cold"), 2) and any(not b.get("restart_argv") for b in backends):
        errors.append("more than 1 cold repetition needs 'restart_argv' on every backend; "
                      "without a restart later requests are warm")
    if errors:
        raise InvalidComparison("; ".join(errors))


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


class _PeakRss:
    """Sample a process's resident memory in-process with psutil while a request runs.

    Any failed sample (process gone, access denied) voids the peak: a partial reading is not evidence.
    """

    def __init__(self, pid: int | None, interval: float = 0.05):
        self.pid, self.interval, self.peak_kb, self.failed = pid, interval, None, False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._proc: Any = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                kb = self._proc.memory_info().rss // 1024
            except (psutil.Error, OSError):
                self.failed = True
                return
            self.peak_kb = max(self.peak_kb or 0, kb)
            self._stop.wait(self.interval)

    def __enter__(self):
        if self.pid:
            try:
                self._proc = psutil.Process(self.pid)
            except (psutil.Error, OSError):
                self.failed = True
                return self
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3)
            if self._thread.is_alive():
                self.failed = True

    @property
    def peak_mb(self) -> float | None:
        return None if self.failed or self.peak_kb is None else self.peak_kb / 1024


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"redirect to {newurl!r} refused", headers, fp)


# No proxies (an environment proxy could forward prompts off the machine) and no redirects.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def _request(url: str, key: str | None, data: bytes | None = None) -> urllib.request.Request:
    if key is not None and not _is_loopback(url):
        raise InvalidComparison("refusing non-loopback authentication")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    if key is not None:
        req.add_unredirected_header("Authorization", f"Bearer {key}")
    return req


def _open(req: urllib.request.Request | str, timeout: float):
    url = req.full_url if isinstance(req, urllib.request.Request) else req
    if not _is_loopback(url):
        raise InvalidComparison(f"refusing non-loopback request to {url!r}")
    return _OPENER.open(req, timeout=timeout)


_IMAGE_MAGIC = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"),
                (b"GIF87a", "image/gif"), (b"GIF89a", "image/gif"))


def image_mime(data: bytes) -> str:
    """The MIME type the image bytes actually are; unknown formats are refused, never mislabelled."""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    for magic, mime in _IMAGE_MAGIC:
        if data.startswith(magic):
            return mime
    raise InvalidComparison("vision image is not PNG, JPEG, GIF or WebP")


def load_images(cases: list[Case], spec_dir: Path) -> dict[str, bytes]:
    """Read every vision image once; the same bytes are sent and fingerprinted."""
    try:
        images = {c.id: (spec_dir / c.image_path).read_bytes() for c in cases if c.kind == "vision"}
    except OSError as exc:
        raise InvalidComparison(f"cannot read a vision image: {exc}") from exc
    for data in images.values():
        image_mime(data)
    return images


def _user_content(case: Case, images: dict[str, bytes]) -> Any:
    if case.kind != "vision":
        return case.prompt
    data = images[case.id]
    url = f"data:{image_mime(data)};base64," + base64.b64encode(data).decode("ascii")
    return [{"type": "text", "text": case.prompt}, {"type": "image_url", "image_url": {"url": url}}]


def build_request(spec: dict, backend: dict, case: Case, images: dict[str, bytes]) -> dict:
    settings = _backend_view(spec, backend)["settings"]
    body = {
        "model": backend["model_id"],
        "messages": [{"role": "user", "content": _user_content(case, images)}],
        "stream": True,
    }
    body.update({k: settings[k] for k in SAMPLING_SETTINGS if settings.get(k) is not None})
    if case.kind == "tool":
        body["tools"] = [{"type": "function", "function": case.tool}]
    return body


class IncompleteStream(ValueError):
    """The server closed the stream before signalling completion."""


def _is_stats_trailer(chunk: Any, choices: Any) -> bool:
    """An OpenAI-style ``{"choices": [], "usage": {...}}`` (or llama.cpp ``timings``) chunk."""
    return choices == [] and any(isinstance(chunk.get(k), dict) for k in ("usage", "timings"))


def _read_stream(resp, started: float) -> tuple[float | None, str, dict]:
    ttft, text, calls, done, finished = None, [], {}, False, False
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            break
        chunk = json.loads(data)
        choices = chunk.get("choices") if isinstance(chunk, dict) else None
        if finished and _is_stats_trailer(chunk, choices):
            continue  # usage/timings sent after the answer finished: not part of the answer
        if finished or not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError(f"malformed stream chunk: {data[:200]}")
        reason = choices[0].get("finish_reason")
        if reason in ("length", "content_filter"):
            raise IncompleteStream(f"incomplete answer: {reason}")
        if reason not in (None, "stop", "tool_calls", "function_call"):
            raise ValueError("malformed finish reason")
        delta = choices[0].get("delta", {})
        if not isinstance(delta, dict):
            raise ValueError("malformed stream delta")
        content = delta.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("malformed content delta")
        if content:
            text.append(content)
        tool_calls = delta.get("tool_calls", [])
        if not isinstance(tool_calls, list):
            raise ValueError("malformed tool_calls delta")
        has_token = bool(content)
        for tc in tool_calls:
            if not isinstance(tc, dict):
                raise ValueError("malformed tool call delta")
            slot = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
            fn = tc.get("function", {})
            name, arguments = (fn.get("name"), fn.get("arguments")) if isinstance(fn, dict) else (0, 0)
            if not all(v is None or isinstance(v, str) for v in (name, arguments)):
                raise ValueError("malformed tool call function delta")
            slot["name"] += name or ""
            slot["arguments"] += arguments or ""
            has_token |= bool(name or arguments)
        if ttft is None and has_token:
            ttft = time.perf_counter() - started
        if reason is not None:
            done = finished = True
    if not done:
        raise IncompleteStream("stream ended before a finish_reason or [DONE]")
    return ttft, "".join(text), calls


def _same_argument(a: Any, b: Any) -> bool:
    """JSON numbers compare by value, but true and false are not 1 and 0."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same_argument(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_argument(a[k], b[k]) for k in a)
    return a == b


def score(case: Case, text: str, calls: dict) -> tuple[bool, str]:
    if case.kind != "tool":
        hit = any(word.lower() in text.lower() for word in case.expect_any)
        return hit, "" if hit else "answer missed every expected keyword"
    if len(calls) != 1:
        return False, f"expected exactly one tool call, got {len(calls)}"
    call = next(iter(calls.values()))
    if call["name"] != case.expect_tool:
        return False, f"called {call['name']!r}, expected {case.expect_tool!r}"
    try:
        args = json.loads(call["arguments"])  # an empty string is not a serialized object
    except json.JSONDecodeError:
        return False, "tool arguments were not valid JSON"
    if not isinstance(args, dict):
        return False, f"tool arguments were {type(args).__name__}, expected an object"
    wrong = {k for k, v in case.expect_args.items() if k not in args or not _same_argument(args[k], v)}
    return (not wrong), "" if not wrong else f"argument mismatch: {sorted(wrong)}"


def _row(backend: dict, case: Case, phase: str, rep: int, error: str | None = None) -> dict:
    return {"backend": backend["name"], "case": case.id, "kind": case.kind, "phase": phase, "rep": rep,
            "ok": False, "ttft_s": None, "total_s": None, "peak_rss_mb": None, "error": error}


def _current_pid(backend: dict) -> int | None:
    """The server PID to sample: re-read from ``server_pid_file`` so restarts are followed."""
    pid_file = backend.get("server_pid_file")
    if pid_file:
        try:
            pid = int(Path(pid_file).read_text(encoding="utf-8-sig").strip())
            return pid if 0 < pid <= 2**31 - 1 else None
        except (OSError, ValueError):
            return None
    pid = backend.get("server_pid")
    return pid if isinstance(pid, int) and not isinstance(pid, bool) else None


def _ip(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """``value`` as an address, an IPv4-mapped IPv6 address (a dual-stack socket) as its IPv4 form."""
    try:
        ip = ipaddress.ip_address(value.split("%", 1)[0])
    except ValueError:
        return None
    return ip.ipv4_mapped or ip if isinstance(ip, ipaddress.IPv6Address) else ip


def _serves(pid: int | None, base_url: str, *, deadline: float | None = None) -> bool:
    """Whether ``pid`` itself owns the loopback listener behind ``base_url``; False when not provable.

    A PID file or ``server_pid`` is only a claim: an unrelated live process (a sleeping child) would
    pass a liveness check and lend its RSS. Proof comes from the OS's socket table of ``pid`` itself
    (psutil; per-process, so it needs no root on macOS): it holds a TCP listener on the URL's port at a
    loopback or wildcard address, *and* it holds the accepted end of a fresh probe connection from
    this harness, so another socket shadowing that port cannot stand in. Gone, access denied or
    unreadable is False.
    """
    if not pid or not _is_loopback(base_url):
        return False
    host, port = _endpoint(base_url)
    wait = threading.Event()
    if deadline is None:
        deadline = time.monotonic() + 2.0
    try:
        proc = psutil.Process(pid)
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        with socket.create_connection((host, port), timeout=min(2.0, left)) as probe:
            ours = (_ip(probe.getsockname()[0]), probe.getsockname()[1])
            for _ in range(50):  # the server accepts the probe asynchronously
                if time.monotonic() >= deadline:
                    return False
                listening = accepted = False
                for conn in proc.net_connections(kind="tcp"):
                    if not conn.laddr or conn.laddr.port != port:
                        continue
                    local = _ip(conn.laddr.ip)
                    if conn.status == psutil.CONN_LISTEN:
                        listening |= local is not None and (local.is_loopback or local.is_unspecified)
                    elif conn.raddr and (_ip(conn.raddr.ip), conn.raddr.port) == ours:
                        accepted |= local is not None and local.is_loopback
                if listening and accepted:
                    return time.monotonic() < deadline
                wait.wait(min(0.02, max(0.0, deadline - time.monotonic())))
    except (psutil.Error, OSError):
        return False
    return False


def _owned_pid(backend: dict) -> int | None:
    """The configured server PID, only when it provably serves ``base_url`` (see ``_serves``)."""
    pid = _current_pid(backend)
    return pid if _serves(pid, backend["base_url"]) else None


# Instance identity is (pid, creation time): a PID alone can be reused or name a process that predates
# the restart. ``_INSTANCE`` on a backend dict binds every later reading to the instance ``_restart``
# certified; a missing certification (``None``) fails every bound reading closed.
_INSTANCE = "_certified_instance"
# Conservative bound on how coarsely the OS stamps process creation (Linux: 1/CLK_TCK, 10 ms), so a
# process created after the restart began can never be stamped at or before that moment.
_CREATE_TIME_GRANULARITY_S = 0.02


def _identity(pid: int | None) -> tuple[int, float] | None:
    """``(pid, creation time)`` of a live, non-zombie process; None when gone or unreadable."""
    if not pid:
        return None
    try:
        proc = psutil.Process(pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return None
        return pid, proc.create_time()
    except (psutil.Error, OSError, ValueError, TypeError):
        return None


def _process_clock() -> tuple[float, float | None]:
    """Now, on the clock psutil stamps process creation with, and (Linux) the boot epoch it hangs off.

    Linux creation times are clock ticks since boot plus ``/proc/stat``'s whole-second boot time, so
    ``time.time()`` can run up to a second ahead of them; read the same boot-relative clock instead.
    """
    if sys.platform.startswith("linux") and hasattr(time, "CLOCK_BOOTTIME"):
        boot = psutil.boot_time()
        return boot + time.clock_gettime(time.CLOCK_BOOTTIME), boot
    return time.time(), None


def _bound_instance_ok(backend: dict) -> bool:
    """Whether a reading may be attributed to the instance this backend is bound to (True if unbound)."""
    if _INSTANCE not in backend:
        return True
    ident = backend[_INSTANCE]
    return ident is not None and _current_pid(backend) == ident[0] and _identity(ident[0]) == ident


def _request_failure(exc: Exception, authenticated: bool) -> str:
    # A server can echo Authorization in a status line, redirect target or malformed stream chunk.
    if not authenticated or isinstance(exc, IncompleteStream):
        return f"{type(exc).__name__}: {exc}"
    if isinstance(exc, urllib.error.HTTPError):
        detail = " (redirect refused)" if 300 <= exc.code < 400 else ""
        return f"HTTPError: HTTP {exc.code}{detail}"
    return f"{type(exc).__name__}: authenticated request or response failed"


def measure(spec: dict, backend: dict, case: Case, images: dict[str, bytes], phase: str, timeout: float,
            rep: int = 0) -> dict:
    key = _api_key(backend)
    row = _row(backend, case, phase, rep)
    url = backend["base_url"].rstrip("/") + "/chat/completions"
    try:
        data = json.dumps(build_request(spec, backend, case, images)).encode("utf-8")
    except (ValueError, TypeError, KeyError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    if not _bound_instance_ok(backend):  # fail closed: never time a server the restart did not certify
        row["error"] = "server instance does not match the certified instance"
        return row
    req = _request(url, key, data)
    owner = _owned_pid(backend)  # RSS of a process not proven to serve base_url is not evidence
    with _PeakRss(owner) as rss:
        started = time.perf_counter()  # after the body is built: encoding time is not server latency
        try:
            with _open(req, timeout) as resp:
                ttft, text, calls = _read_stream(resp, started)
            row["total_s"] = time.perf_counter() - started
            row["ttft_s"] = ttft
            row["ok"], reason = score(case, text, calls)
            if key:  # a wrong tool name comes from the server
                reason = reason.replace(key, "[redacted]")
            row["error"] = reason or None
        except (http.client.HTTPException, OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
            # One bad reply is a failed row, never a lost run.
            row["total_s"] = time.perf_counter() - started
            row["error"] = _request_failure(exc, key is not None)
    # A PID file that moved on mid-request no longer names the process that was sampled.
    row["peak_rss_mb"] = rss.peak_mb if owner is not None and _current_pid(backend) == owner else None
    if not _bound_instance_ok(backend):  # the instance changed under the request: none of it is evidence
        row.update(ok=False, peak_rss_mb=None, error="server instance changed during the request")
    return row


def _restart(backend: dict, timeout: float) -> tuple[int, float] | None:
    """Run the backend's short-lived restart command, then wait for a new server process to answer.

    ``restart_argv`` must exit once the server has been (re)launched in the background; the
    command and the readiness wait share one ``timeout`` budget. Ready means ``server_pid_file``
    names a live process *created after the restart began* (so a stale or missing PID file cannot
    be satisfied by a listener that already existed), the instance named before the restart is
    gone (its PID dead or reused by another process), ``/models`` answers, and that new process
    itself owns the loopback listener serving ``base_url`` (``_serves``), still unchanged once the
    checks finish. Returns that instance's ``(pid, creation time)``, to which callers bind every
    later reading (``_INSTANCE``); None without ``restart_argv``. Anything else fails closed.
    """
    argv = backend.get("restart_argv")
    if not argv:
        return None
    models = _request(backend["base_url"].rstrip("/") + "/models", _api_key(backend))
    deadline = time.monotonic() + timeout
    old = _identity(_current_pid(backend))
    began, boot = _process_clock()
    # Let the creation-time clock tick past ``began`` before the command can create anything, so
    # "stamped after began" is provable despite coarse OS stamps (real wait: tests may fake sleep).
    threading.Event().wait(_CREATE_TIME_GRANULARITY_S)
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("restart budget exhausted before launch")
    subprocess.run(argv, check=True, timeout=left, stdin=subprocess.DEVNULL)
    while (left := deadline - time.monotonic()) > 0:
        new_pid = _current_pid(backend)
        new = _identity(new_pid)
        fresh = (new is not None and new[1] > began
                 and (boot is None or psutil.boot_time() == boot))  # a stepped clock proves nothing
        if fresh and (old is None or _identity(old[0]) != old):
            try:
                with _open(models, min(2.0, left)):
                    pass
            except (http.client.HTTPException, OSError):
                pass
            else:
                if (_serves(new_pid, backend["base_url"], deadline=deadline)
                        and _current_pid(backend) == new_pid and _identity(new_pid) == new
                        and time.monotonic() < deadline):
                    return new
        time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
    raise TimeoutError(f"{backend['name']} did not come back as a new process serving its base_url after restart")


def _restart_failure(exc: BaseException) -> str:
    """A restart failure as persisted: exception type and exit status only, never argv, URLs or paths."""
    status = getattr(exc, "returncode", None) if isinstance(exc, subprocess.CalledProcessError) else None
    detail = f" (exit status {status})" if isinstance(status, int) and not isinstance(status, bool) else ""
    return f"restart failed: {type(exc).__name__}{detail}"


def _positive_int(value: Any) -> int | None:
    return value if _int_at_least(value, 1) else None


def _context_reports(url: str, payload: Any, model_id: str) -> list[int]:
    """Direct, model-identified context sizes only: nothing found by searching nested data."""
    if not isinstance(payload, dict):
        return []
    if url.endswith("/props"):  # llama.cpp: trust it only when it names the selected model
        alias, path = payload.get("model_alias"), payload.get("model_path")
        if any(v is not None and not isinstance(v, str) for v in (alias, path)):
            return []
        names = (alias, Path(path or "").name)
        settings = payload.get("default_generation_settings")
        found = _positive_int(settings.get("n_ctx")) if isinstance(settings, dict) else None
        return [found] if model_id in names and found else []
    models = payload.get("data")
    entries = [m for m in models if isinstance(m, dict) and m.get("id") == model_id] if isinstance(models, list) else []
    return [v for m in entries for k in ("context_length", "max_model_len") if (v := _positive_int(m.get(k)))]


def probe_context(backend: dict, timeout: float) -> int | None:
    """The selected model's loaded context window; None when unknown or reports conflict.

    On a backend bound to a restarted instance (``_INSTANCE``), None unless that same instance
    answered: checked before and after the probe.
    """
    key = _api_key(backend)
    if not _bound_instance_ok(backend):
        return None
    base = backend["base_url"].rstrip("/")
    reports: list[int] = []
    for url in (base.removesuffix("/v1") + "/props", base + "/models"):
        req = _request(url, key)
        try:
            with _open(req, min(timeout, 5)) as resp:
                payload = json.loads(resp.read(1 << 20).decode("utf-8", "replace"))
        except (http.client.HTTPException, OSError, ValueError):
            continue
        reports.extend(_context_reports(url, payload, backend["model_id"]))
    if not _bound_instance_ok(backend):
        return None
    return reports[0] if reports and len(set(reports)) == 1 else None


def host_info() -> dict:
    """Machine facts via hermes_platform, plus a stable id so results from two Macs never pool."""
    system, arch = host_facts.os_family(), host_facts.native_arch()
    cpu, ram = host_facts.cpu_model(), host_facts.ram_total_bytes()
    return {"system": system, "arch": arch, "cpu": cpu, "ram_bytes": ram,
            "host_id": _fingerprint([socket.gethostname(), system, arch, cpu, ram]),
            "apple_silicon": system == "darwin" and arch == "arm64"}


def cases_fingerprint(cases: list[Case], images: dict[str, bytes]) -> str:
    """Case identity including each image's bytes, so a swapped image never looks identical."""
    ident = []
    for case in cases:
        entry = dict(case.__dict__)
        if case.kind == "vision":
            entry["image_sha256"] = hashlib.sha256(images[case.id]).hexdigest()
        ident.append(entry)
    return _fingerprint(ident)


def backend_definition(spec: dict, backend: dict) -> str:
    """Stable hash of everything that defines a backend; raw commands and paths are never written out."""
    keys = ("base_url", "model_id", "restart_argv", "server_pid_file", "server_pid")
    return _fingerprint({**{k: backend.get(k) for k in keys}, **_backend_view(spec, backend)})


def expected_matrix(manifest: dict, cold_kind: str) -> list[list]:
    """Every (phase, case, repetition) a backend must have measured exactly once."""
    cases, runs = manifest["cases"], manifest["runs"]
    if cold_kind == "first_request":
        cells = [["cold" if i == 0 else "warmup", c, 0] for i, c in enumerate(cases)]
    else:  # every cold request on a fresh process, then one warm-up pass on the last one
        cells = [["cold", c, r] for r in range(runs["cold"]) for c in cases] + [["warmup", c, 0] for c in cases]
    return sorted(cells + [["warm", c, r] for r in range(runs["warm"]) for c in cases])


def run(spec: dict, spec_dir: Path, timeout: float = 120.0) -> dict:
    validate_spec(spec)
    cases = [parse_case(c, i) for i, c in enumerate(spec["cases"])]
    images = load_images(cases, spec_dir)
    restarts = bool(spec["backends"][0].get("restart_argv"))
    rows: list[dict] = []
    context: dict[str, list[int | None]] = {}
    instances: dict[str, dict] = {}  # retain one instance across context checks and warm rounds
    if not restarts:
        seen = set()
        for backend in spec["backends"]:
            if backend.get("server_pid_file") or backend.get("server_pid") is not None:
                identity = _identity(_current_pid(backend))
                if identity is not None:
                    if identity in seen:
                        raise InvalidComparison("first-request backends must use distinct server processes")
                    seen.add(identity)
                instances[backend["name"]] = {**backend, _INSTANCE: identity}
    for backend in spec["backends"]:
        readings = context[backend["name"]] = []
        if not restarts:
            backend = instances.get(backend["name"], backend)
            # Only the very first request to a server that has not been hit yet is cold;
            # the rest of that pass is warm-up and counts towards neither median.
            rows.extend(measure(spec, backend, case, images, "cold" if i == 0 else "warmup", timeout)
                        for i, case in enumerate(cases))
            readings.append(probe_context(backend, timeout))
            continue
        last: dict = {**backend, _INSTANCE: None}  # no certified instance yet: warm rows fail closed
        for rep in range(spec["runs"]["cold"]):
            for case in cases:  # restart before every request labelled cold
                try:
                    instance = {**backend, _INSTANCE: _restart(backend, timeout)}
                except (OSError, subprocess.SubprocessError, TimeoutError, InvalidComparison) as exc:
                    rows.append(_row(backend, case, "cold", rep, _restart_failure(exc)))
                    readings.append(None)  # an instance that never came up has no verified context
                    continue
                last = instance  # cold, its context and later warm rows are bound to this very instance
                rows.append(measure(spec, instance, case, images, "cold", timeout, rep))
                readings.append(probe_context(instance, timeout))  # every instance, not just the last
        instances[backend["name"]] = last
        # The last instance serves the warm rounds: warm every case on it once, as without restarts.
        rows.extend(measure(spec, last, case, images, "warmup", timeout) for case in cases)
    # Warm rounds alternate backends so slow drift (thermal, background load) hits each side.
    # Rotate the starting backend each round so no side always runs first.
    for rep in range(spec["runs"]["warm"]):
        shift = rep % len(spec["backends"])
        for backend in spec["backends"][shift:] + spec["backends"][:shift]:
            bound = instances.get(backend["name"], backend)
            rows.extend(measure(spec, bound, case, images, "warm", timeout, rep) for case in cases)
    return {
        "schema": SCHEMA_VERSION,
        "run_id": uuid.uuid4().hex,
        "label": spec.get("label", ""),
        "host": host_info(),
        "matched": {key: _backend_view(spec, spec["backends"][0])[key] for key in MATCHED_KEYS},
        "cases_fingerprint": cases_fingerprint(cases, images),
        "manifest": {"cases": [c.id for c in cases], "runs": {"cold": spec["runs"]["cold"], "warm": spec["runs"]["warm"]}},
        "backends": [{"name": b["name"], "model_id": b["model_id"], "definition": backend_definition(spec, b),
                      "cold_kind": "restarted" if restarts else "first_request",
                      "context_tokens_reported": context[b["name"]]}
                     for b in spec["backends"]],
        "baseline": spec.get("baseline") or spec["backends"][0]["name"],
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


RESULT_KEYS = ("host", "matched", "cases_fingerprint", "manifest", "backends", "baseline", "rows")


def validate_results(results: Any) -> None:
    """Refuse a results file that is from another schema, lacks metadata, or misses any sample."""
    if not isinstance(results, dict) or results.get("schema") != SCHEMA_VERSION:
        raise InvalidComparison(f"results must use schema {SCHEMA_VERSION}; re-run with this harness version")
    missing = [k for k in RESULT_KEYS if not results.get(k)]
    host = results.get("host")
    if missing or not isinstance(host, dict) or not _nonempty_str(host.get("host_id")):
        raise InvalidComparison(f"results lack required metadata: {missing or ['host.host_id']}")
    try:
        if not isinstance(results["matched"], dict) or _check_required(results["matched"], "report"):
            raise InvalidComparison("invalid matched hardware, model or settings")
        if not all(_nonempty_str(host.get(k)) for k in ("system", "arch")):
            raise InvalidComparison("invalid host metadata")
        if not _nonempty_str(results.get("run_id")):
            raise InvalidComparison("missing run identifier")
        apple = host["system"] == "darwin" and host["arch"] == "arm64"
        if host.get("apple_silicon") is not apple:
            raise InvalidComparison("inconsistent host eligibility")
        names = [b["name"] for b in results["backends"]]
        if len(set(names)) != len(names) or len(names) < 2:
            raise InvalidComparison("need distinct backends")
        if results["baseline"] not in names or any(
                not _nonempty_str(b.get(k)) for b in results["backends"] for k in ("definition", "model_id", "name")):
            raise InvalidComparison("results lack a baseline or backend definitions")
        if len({b["definition"] for b in results["backends"]}) != len(names):
            raise InvalidComparison("backend definitions must be distinct")
        kinds = {b["cold_kind"] for b in results["backends"]}
        if len(kinds) != 1 or not kinds <= {"first_request", "restarted"}:
            raise InvalidComparison(f"backends used different or unknown cold protocols: {sorted(map(str, kinds))}")
        manifest = results["manifest"]
        cases, runs = manifest["cases"], manifest["runs"]
        cold, warm = runs["cold"], runs["warm"]
        if (not isinstance(cases, list) or not cases or not all(_nonempty_str(c) for c in cases)
                or len(set(cases)) != len(cases) or not _int_at_least(cold, 1) or not _int_at_least(warm, 2)
                or ("first_request" in kinds and cold != 1)
                or (cold + warm) * len(cases) * len(names) > len(results["rows"])):
            raise InvalidComparison("invalid or incomplete run manifest")
        case_kinds = {}
        for row in results["rows"]:
            if row["kind"] not in CASE_KINDS or case_kinds.setdefault(row["case"], row["kind"]) != row["kind"]:
                raise InvalidComparison("unknown or inconsistent case kind")
            if (not isinstance(row["ok"], bool)
                    or not _int_at_least(row["rep"], 0)
                    or any(row[k] is not None and not _positive(row[k])
                           for k in ("ttft_s", "total_s", "peak_rss_mb"))):
                raise InvalidComparison("invalid measurement")
        instances = 1 if kinds == {"first_request"} else cold * len(cases)
        for backend in results["backends"]:
            got = sorted([r["phase"], r["case"], r["rep"]] for r in results["rows"] if r["backend"] == backend["name"])
            if got != expected_matrix(manifest, backend["cold_kind"]):
                raise InvalidComparison(f"{backend['name']}: samples do not match the run manifest")
            readings = backend["context_tokens_reported"]
            if (not isinstance(readings, list) or len(readings) != instances
                    or any(v is not None and not _int_at_least(v, 1) for v in readings)):
                raise InvalidComparison(f"{backend['name']}: needs one context reading per server instance")
        if any(r["backend"] not in names for r in results["rows"]):
            raise InvalidComparison("results contain rows for an undeclared backend")
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise InvalidComparison(f"malformed results: {exc!r}") from exc


def merge_results(results: list[dict]) -> dict:
    """Combine result files only when they measured the same thing on the same hardware."""
    if not results:
        raise InvalidComparison("no results to report")
    for one in results:
        validate_results(one)
    first = results[0]
    for other in results[1:]:
        for key in ("matched", "cases_fingerprint", "manifest", "baseline", "backends"):
            if _fingerprint(other.get(key)) != _fingerprint(first.get(key)):
                raise InvalidComparison(f"results differ on '{key}'; they are not a matched comparison")
        if _fingerprint(other.get("host")) != _fingerprint(first.get("host")):
            raise InvalidComparison("results come from different hosts")
    if len({r["run_id"] for r in results}) != len(results):
        raise InvalidComparison("duplicate run: each measurement file may contribute only once")
    merged = dict(first)
    merged["rows"] = [row for r in results for row in r.get("rows", [])]
    return merged


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 and math.isfinite(value)


def _median(values: list[float]) -> float | None:
    return float(statistics.median(Decimal(str(v)) for v in values)) if values else None


def summarize(results: dict) -> dict:
    backends = sorted({row["backend"] for row in results["rows"]})
    if len(backends) < 2:
        raise InvalidComparison("results contain fewer than two backends")
    summary = {}
    for name in backends:
        rows = [r for r in results["rows"] if r["backend"] == name]
        by_kind = {}
        for kind in CASE_KINDS:
            subset = [r for r in rows if r["kind"] == kind]
            if subset:
                by_kind[kind] = f"{sum(r['ok'] for r in subset)}/{len(subset)}"
        rss = [r["peak_rss_mb"] for r in rows if r["peak_rss_mb"] is not None]
        summary[name] = {
            "requests": len(rows),
            # Every sample succeeded with a usable timing: the only evidence a verdict may rest on.
            "complete": all(r["ok"] and _positive(r["ttft_s"]) and _positive(r["total_s"]) for r in rows),
            "passed": sum(r["ok"] for r in rows),
            "pass_by_kind": by_kind,
            "cold_ttft_median_s": _median([r["ttft_s"] for r in rows if r["phase"] == "cold" and r["ttft_s"] is not None]),
            "warm_ttft_median_s": _median([r["ttft_s"] for r in rows if r["phase"] == "warm" and r["ttft_s"] is not None]),
            "peak_rss_mb": max(rss) if len(rss) == len(rows) else None,
            "failures": [{k: r[k] for k in ("case", "phase", "error")} for r in rows if not r["ok"]],
        }
    return summary


def verdict(results: dict, summary: dict) -> dict:
    """Keep defaults unless a candidate is faster with no quality or reliability loss on Apple hardware."""
    baseline = results["baseline"]
    if baseline not in summary:
        raise InvalidComparison(f"baseline {baseline!r} has no rows")
    base = summary[baseline]
    notes = []
    apple = results.get("host", {}).get("apple_silicon") is True
    if not apple:
        notes.append("not measured on Apple silicon: no Apple performance conclusion can be drawn")
    winners = []
    for name, cand in summary.items():
        if name == baseline:
            continue
        if not all(side["complete"] and _positive(side["warm_ttft_median_s"]) for side in (base, cand)):
            notes.append(f"{name}: a request failed or lacks a positive timing on one side; insufficient evidence")
            continue
        gain = 1 - cand["warm_ttft_median_s"] / base["warm_ttft_median_s"]
        cutoff = Decimal(str(base["warm_ttft_median_s"])) * (1 - Decimal(str(MIN_SPEEDUP)))
        if Decimal(str(cand["warm_ttft_median_s"])) > cutoff:
            notes.append(f"{name}: warm first-token gain {gain:.0%} is below the {MIN_SPEEDUP:.0%} bar")
            continue
        if not all(_positive(side["peak_rss_mb"]) for side in (base, cand)):
            notes.append(f"{name}: peak memory unknown on one side (set 'server_pid' or 'server_pid_file' to the "
                         "process that itself owns base_url's loopback listener); "
                         "insufficient evidence")
            continue
        if cand["peak_rss_mb"] > base["peak_rss_mb"]:
            notes.append(f"{name} is faster but used more peak memory than {baseline}")
            continue
        winners.append(name)
    want = (results.get("matched") or {}).get("settings", {}).get("context_tokens")
    reported = {b.get("name"): b.get("context_tokens_reported") for b in results.get("backends") or []}
    if not want or set(reported) != set(summary) or any(
            not isinstance(v, list) or not v or any(x != want for x in v) for v in reported.values()):
        notes.append(f"context window not verified as {want} on every backend (reported: {reported}); "
                     "no candidate can clear the bar")
        winners = []
    return {
        "keep_defaults": True,  # this harness never changes defaults; it only reports evidence
        "candidate_cleared_bar": winners if apple else [],
        "notes": notes,
    }


def report(paths: list[str]) -> dict:
    results = merge_results([json.loads(Path(p).read_text(encoding="utf-8-sig")) for p in paths])
    summary = summarize(results)
    return {"label": results.get("label", ""), "host": results["host"], "matched": results["matched"],
            "baseline": results["baseline"], "summary": summary, "verdict": verdict(results, summary)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    plan_p = sub.add_parser("plan", help="validate a spec and print what would run (sends nothing)")
    plan_p.add_argument("spec")
    run_p = sub.add_parser("run", help="run the comparison (needs --run)")
    run_p.add_argument("spec")
    run_p.add_argument("--run", action="store_true", help="opt in: actually send requests to the local servers")
    run_p.add_argument("--out", required=True)
    run_p.add_argument("--timeout", type=float, default=120.0)
    rep_p = sub.add_parser("report", help="summarize one or more matched results files")
    rep_p.add_argument("results", nargs="+")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "report":
            print(json.dumps(report(args.results), indent=2))
            return 0
        spec_path = Path(args.spec)
        spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
        validate_spec(spec)
        if args.cmd == "plan" or not args.run:
            warmup = 1 if spec["backends"][0].get("restart_argv") else 0  # restarted: one warm-up pass
            per_backend = len(spec["cases"]) * (int(spec["runs"]["cold"]) + warmup + int(spec["runs"]["warm"]))
            print(json.dumps({"valid": True, "sent": 0, "backends": [b["name"] for b in spec["backends"]],
                              "requests_per_backend": per_backend,
                              "note": "nothing sent; pass 'run --run' to measure"}, indent=2))
            return 0 if args.cmd == "plan" else 2
        results = run(spec, spec_path.parent, timeout=args.timeout)
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps({"written": args.out, "rows": len(results["rows"]),
                          "failed": sum(not r["ok"] for r in results["rows"])}))
        return 0
    except InvalidComparison as exc:
        print(f"invalid comparison: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
