#!/usr/bin/env python3
"""Matched, opt-in comparison of local OpenAI-compatible inference servers.

Compare two or more local backends (say, Hermes' managed llama-server and an
MLX server you started yourself) on the SAME machine, model, quantization,
sampling settings and case set. For every request it records time to first
token, total time, the server process's peak resident memory (when a PID is
given), and whether the answer passed the case's check (vision keyword, exact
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
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hermes_platform.host import facts as host_facts

SCHEMA_VERSION = 2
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
        errors.extend(f"{name}: '{key}.{field}' is required" for field in required if section.get(field) in (None, ""))
    settings = view.get("settings")
    if isinstance(settings, dict):
        unknown = sorted(set(settings) - set(ALLOWED_SETTINGS))
        if unknown:
            errors.append(f"{name}: unsupported settings {unknown} (supported: {list(ALLOWED_SETTINGS)})")
        for field, value in settings.items():
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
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
    for backend in backends:
        name = backend.get("name") or "?"
        if not _nonempty_str(backend.get("base_url")) or not _nonempty_str(backend.get("model_id")):
            errors.append(f"{name}: 'base_url' and 'model_id' are required")
        elif not _is_loopback(backend["base_url"]):
            errors.append(f"{name}: base_url must be a loopback host (127.0.0.1, ::1, localhost)")
        argv = backend.get("restart_argv")
        if argv is not None and not (isinstance(argv, list) and argv and all(isinstance(a, str) for a in argv)):
            errors.append(f"{name}: 'restart_argv' must be a non-empty list of strings")
        if argv and backend.get("server_pid") and not backend.get("server_pid_file"):
            errors.append(f"{name}: 'restart_argv' replaces the process, so give 'server_pid_file' instead of a "
                          "fixed 'server_pid'")
        view = _backend_view(spec, backend)
        errors.extend(_check_required(view, name))
        views.append((name, view))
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
    elif runs["cold"] > 1 and any(not b.get("restart_argv") for b in backends):
        errors.append("more than 1 cold repetition needs 'restart_argv' on every backend; "
                      "without a restart later requests are warm")
    if errors:
        raise InvalidComparison("; ".join(errors))


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


class _PeakRss:
    """Sample a process's resident memory while a request runs (``ps``: Linux and macOS)."""

    def __init__(self, pid: int | None, interval: float = 0.05):
        self.pid, self.interval, self.peak_kb = pid, interval, None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self) -> int | None:
        try:
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(self.pid)], capture_output=True, check=False,
                                 text=True, encoding="utf-8", timeout=2, stdin=subprocess.DEVNULL)
            return int(out.stdout.strip()) if out.stdout.strip() else None
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            kb = self._sample()
            if kb is not None:
                self.peak_kb = max(self.peak_kb or 0, kb)
            self._stop.wait(self.interval)

    def __enter__(self):
        if self.pid:
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self.pid:
            self._thread.join(timeout=3)

    @property
    def peak_mb(self) -> float | None:
        return None if self.peak_kb is None else round(self.peak_kb / 1024, 1)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"redirect to {newurl!r} refused", headers, fp)


# No proxies (an environment proxy could forward prompts off the machine) and no redirects.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def _open(req: urllib.request.Request | str, timeout: float):
    url = req.full_url if isinstance(req, urllib.request.Request) else req
    if not _is_loopback(url):
        raise InvalidComparison(f"refusing non-loopback request to {url!r}")
    return _OPENER.open(req, timeout=timeout)


def _image_bytes(case: Case, spec_dir: Path) -> bytes:
    return (spec_dir / case.image_path).read_bytes()


def _user_content(case: Case, spec_dir: Path) -> Any:
    if case.kind != "vision":
        return case.prompt
    url = "data:image/png;base64," + base64.b64encode(_image_bytes(case, spec_dir)).decode("ascii")
    return [{"type": "text", "text": case.prompt}, {"type": "image_url", "image_url": {"url": url}}]


def build_request(spec: dict, backend: dict, case: Case, spec_dir: Path) -> dict:
    settings = _backend_view(spec, backend)["settings"]
    body = {
        "model": backend["model_id"],
        "messages": [{"role": "user", "content": _user_content(case, spec_dir)}],
        "stream": True,
    }
    body.update({k: settings[k] for k in SAMPLING_SETTINGS if settings.get(k) is not None})
    if case.kind == "tool":
        body["tools"] = [{"type": "function", "function": case.tool}]
    return body


class IncompleteStream(ValueError):
    """The server closed the stream before signalling completion."""


def _read_stream(resp, started: float) -> tuple[float | None, str, dict]:
    ttft, text, calls, done = None, [], {}, False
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
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError(f"malformed stream chunk: {data[:200]}")
        delta = choices[0].get("delta") or {}
        if not isinstance(delta, dict):
            raise ValueError("malformed stream delta")
        content = delta.get("content")
        if isinstance(content, str) and content:
            text.append(content)
        tool_calls = delta.get("tool_calls") or []
        if not isinstance(tool_calls, list):
            raise ValueError("malformed tool_calls delta")
        for tc in tool_calls:
            if not isinstance(tc, dict):
                raise ValueError("malformed tool call delta")
            slot = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
            fn = tc.get("function") or {}
            slot["name"] += str(fn.get("name") or "")
            slot["arguments"] += str(fn.get("arguments") or "")
        if ttft is None and (content or tool_calls):
            ttft = time.perf_counter() - started
        if choices[0].get("finish_reason"):
            done = True
    if not done:
        raise IncompleteStream("stream ended before a finish_reason or [DONE]")
    return ttft, "".join(text), calls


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
        args = json.loads(call["arguments"] or "{}")
    except json.JSONDecodeError:
        return False, "tool arguments were not valid JSON"
    if not isinstance(args, dict):
        return False, f"tool arguments were {type(args).__name__}, expected an object"
    wrong = {k: v for k, v in case.expect_args.items() if args.get(k) != v}
    return (not wrong), "" if not wrong else f"argument mismatch: {sorted(wrong)}"


def _row(backend: dict, case: Case, phase: str, error: str | None = None) -> dict:
    return {"backend": backend["name"], "case": case.id, "kind": case.kind, "phase": phase,
            "ok": False, "ttft_s": None, "total_s": None, "peak_rss_mb": None, "error": error}


def _current_pid(backend: dict) -> int | None:
    """The server PID to sample: re-read from ``server_pid_file`` so restarts are followed."""
    pid_file = backend.get("server_pid_file")
    if pid_file:
        try:
            return int(Path(pid_file).read_text(encoding="utf-8-sig").strip())
        except (OSError, ValueError):
            return None
    pid = backend.get("server_pid")
    return pid if isinstance(pid, int) and not isinstance(pid, bool) else None


def measure(spec: dict, backend: dict, case: Case, spec_dir: Path, phase: str, timeout: float) -> dict:
    row = _row(backend, case, phase)
    url = backend["base_url"].rstrip("/") + "/chat/completions"
    with _PeakRss(_current_pid(backend)) as rss:
        started = time.perf_counter()
        try:
            data = json.dumps(build_request(spec, backend, case, spec_dir)).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with _open(req, timeout) as resp:
                ttft, text, calls = _read_stream(resp, started)
            row["total_s"] = round(time.perf_counter() - started, 4)
            row["ttft_s"] = None if ttft is None else round(ttft, 4)
            row["ok"], reason = score(case, text, calls)
            row["error"] = reason or None
        except (http.client.HTTPException, OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
            # One bad reply is a failed row, never a lost run.
            row["total_s"] = round(time.perf_counter() - started, 4)
            row["error"] = f"{type(exc).__name__}: {exc}"
    row["peak_rss_mb"] = rss.peak_mb
    return row


def _restart(backend: dict, timeout: float) -> str:
    """Run the backend's optional restart command, then wait until /models answers."""
    argv = backend.get("restart_argv")
    if not argv:
        return "first_request"
    subprocess.run(argv, check=True, timeout=timeout, stdin=subprocess.DEVNULL)
    deadline = time.monotonic() + timeout
    models = backend["base_url"].rstrip("/") + "/models"
    while time.monotonic() < deadline:
        try:
            with _open(models, 2):
                return "restarted"
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)
    raise TimeoutError(f"{backend['name']} did not come back after restart")


def _find_context(payload: Any) -> int | None:
    """First context-window size a llama.cpp/MLX/vLLM style payload reports."""
    if isinstance(payload, dict):
        for key in ("n_ctx", "context_length", "max_model_len", "max_context_length"):
            value = payload.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
        values = payload.values()
    elif isinstance(payload, list):
        values = payload
    else:
        return None
    for value in values:
        found = _find_context(value)
        if found is not None:
            return found
    return None


def probe_context(backend: dict, timeout: float) -> int | None:
    """Ask the server for its loaded context window (``/props`` then ``/models``); None when unknown."""
    base = backend["base_url"].rstrip("/")
    root = base.removesuffix("/v1")
    for url in (root + "/props", base + "/models"):
        try:
            with _open(url, min(timeout, 5)) as resp:
                payload = json.loads(resp.read(1 << 20).decode("utf-8", "replace"))
            if url.endswith("/models"):
                models = payload.get("data") if isinstance(payload, dict) else None
                if not isinstance(models, list):
                    continue
                payload = next((m for m in models if isinstance(m, dict) and m.get("id") == backend["model_id"]), None)
            found = _find_context(payload)
        except (http.client.HTTPException, OSError, ValueError):
            continue
        if found is not None:
            return found
    return None


def host_info() -> dict:
    """Machine facts via hermes_platform, plus a stable id so results from two Macs never pool."""
    system, arch = host_facts.os_family(), host_facts.native_arch()
    cpu, ram = host_facts.cpu_model(), host_facts.ram_total_bytes()
    return {"system": system, "arch": arch, "cpu": cpu, "ram_bytes": ram,
            "host_id": _fingerprint([socket.gethostname(), system, arch, cpu, ram]),
            "apple_silicon": system == "darwin" and arch == "arm64"}


def cases_fingerprint(cases: list[Case], spec_dir: Path) -> str:
    """Case identity including each image's bytes, so a swapped image never looks identical."""
    ident = []
    for case in cases:
        entry = {k: v for k, v in case.__dict__.items()}
        if case.kind == "vision":
            entry["image_sha256"] = hashlib.sha256(_image_bytes(case, spec_dir)).hexdigest()
        ident.append(entry)
    return _fingerprint(ident)


def run(spec: dict, spec_dir: Path, timeout: float = 120.0) -> dict:
    validate_spec(spec)
    cases = [parse_case(c, i) for i, c in enumerate(spec["cases"])]
    try:
        fingerprint = cases_fingerprint(cases, spec_dir)
    except OSError as exc:
        raise InvalidComparison(f"cannot read a vision image: {exc}") from exc
    rows, cold_kind, context = [], {}, {}
    for backend in spec["backends"]:
        if not backend.get("restart_argv"):
            # Only the very first request to a server that has not been hit yet is cold;
            # the rest of that pass is warm-up and counts towards neither median.
            cold_kind[backend["name"]] = "first_request"
            rows.extend(measure(spec, backend, case, spec_dir, "cold" if i == 0 else "warmup", timeout)
                        for i, case in enumerate(cases))
            continue
        for _ in range(spec["runs"]["cold"]):
            for case in cases:  # restart before every request labelled cold
                try:
                    cold_kind[backend["name"]] = _restart(backend, timeout)
                except (OSError, subprocess.SubprocessError, TimeoutError, InvalidComparison) as exc:
                    rows.append(_row(backend, case, "cold", f"restart failed: {exc}"))
                    continue
                rows.append(measure(spec, backend, case, spec_dir, "cold", timeout))
    for backend in spec["backends"]:
        context[backend["name"]] = probe_context(backend, timeout)
    # Warm rounds alternate backends so slow drift (thermal, background load) hits each side.
    for _ in range(spec["runs"]["warm"]):
        for backend in spec["backends"]:
            rows.extend(measure(spec, backend, case, spec_dir, "warm", timeout) for case in cases)
    return {
        "schema": SCHEMA_VERSION,
        "label": spec.get("label", ""),
        "host": host_info(),
        "matched": {key: _backend_view(spec, spec["backends"][0])[key] for key in MATCHED_KEYS},
        "cases_fingerprint": fingerprint,
        "backends": [{"name": b["name"], "model_id": b["model_id"], "cold_kind": cold_kind.get(b["name"], "not_run"),
                      "context_tokens_reported": context.get(b["name"])}
                     for b in spec["backends"]],
        "baseline": spec.get("baseline") or spec["backends"][0]["name"],
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def merge_results(results: list[dict]) -> dict:
    """Combine result files only when they measured the same thing on the same hardware."""
    if not results:
        raise InvalidComparison("no results to report")
    first = results[0]
    if not (first.get("host") or {}).get("host_id"):
        raise InvalidComparison("results lack a host_id; re-run with this harness version")
    for other in results[1:]:
        for key in ("schema", "matched", "cases_fingerprint", "baseline", "backends"):
            if _fingerprint(other.get(key)) != _fingerprint(first.get(key)):
                raise InvalidComparison(f"results differ on '{key}'; they are not a matched comparison")
        if _fingerprint(other.get("host")) != _fingerprint(first.get("host")):
            raise InvalidComparison("results come from different hosts")
    merged = dict(first)
    merged["rows"] = [row for r in results for row in r.get("rows", [])]
    return merged


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 4) if values else None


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
    if not results.get("host", {}).get("apple_silicon"):
        notes.append("not measured on Apple silicon: no Apple performance conclusion can be drawn")
    winners = []
    for name, cand in summary.items():
        if name == baseline:
            continue
        if not base["passed"] or base["requests"] != cand["requests"]:
            notes.append(f"{name}: insufficient successful baseline or unequal request counts")
            continue
        if cand["passed"] < base["passed"]:
            notes.append(f"{name} passed fewer cases than {baseline}")
            continue
        if not (cand["warm_ttft_median_s"] and base["warm_ttft_median_s"]):
            notes.append(f"{name}: warm first-token time missing on one side")
            continue
        gain = 1 - cand["warm_ttft_median_s"] / base["warm_ttft_median_s"]
        if gain < MIN_SPEEDUP:
            notes.append(f"{name}: warm first-token gain {gain:.0%} is below the {MIN_SPEEDUP:.0%} bar")
            continue
        if cand["peak_rss_mb"] is None or base["peak_rss_mb"] is None:
            notes.append(f"{name}: peak memory unknown on one side (set 'server_pid' or 'server_pid_file'); "
                         "insufficient evidence")
            continue
        if cand["peak_rss_mb"] > base["peak_rss_mb"]:
            notes.append(f"{name} is faster but used more peak memory than {baseline}")
            continue
        if cand["cold_ttft_median_s"] is None or base["cold_ttft_median_s"] is None:
            notes.append(f"{name}: cold first-token time missing on one side; insufficient evidence")
            continue
        winners.append(name)
    want = (results.get("matched") or {}).get("settings", {}).get("context_tokens")
    reported = {b.get("name"): b.get("context_tokens_reported") for b in results.get("backends") or []}
    if not want or set(reported) != set(summary) or any(v != want for v in reported.values()):
        notes.append(f"context window not verified as {want} on every backend (reported: {reported}); "
                     "no candidate can clear the bar")
        winners = []
    apple = bool(results.get("host", {}).get("apple_silicon"))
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
            per_backend = len(spec["cases"]) * (int(spec["runs"]["cold"]) + int(spec["runs"]["warm"]))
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
