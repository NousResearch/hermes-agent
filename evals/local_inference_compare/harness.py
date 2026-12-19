#!/usr/bin/env python3
"""Matched, opt-in comparison of local OpenAI-compatible inference servers.

Compare two or more local backends (say, Hermes' managed llama-server and an
MLX server you started yourself) on the SAME machine, model, quantization,
sampling settings and case set. For every request it records time to first
token, total time, the server process's peak resident memory (when a PID is
given), and whether the answer passed the case's check (vision keyword, exact
tool call, text keyword). Every failure is kept in the results file.

Nothing is sent unless you pass ``--run``: without it the spec is only
validated and the plan printed. Endpoints must be loopback hosts, so the
harness can never reach a paid or remote API. It never edits Hermes config;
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
import ipaddress
import json
import platform
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
CASE_KINDS = ("text", "vision", "tool")
# Keys every backend must agree on for the comparison to be "matched".
MATCHED_KEYS = ("hardware", "model", "settings")
REQUIRED_HARDWARE = ("chip", "memory_gb")
REQUIRED_MODEL = ("family", "quantization")
REQUIRED_SETTINGS = ("temperature", "max_tokens", "context_tokens")
# A candidate must beat the baseline's warm TTFT median by this fraction.
MIN_SPEEDUP = 0.10


class InvalidComparison(ValueError):
    """The spec or results cannot support a like-for-like comparison."""


def _fingerprint(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _is_loopback(base_url: str) -> bool:
    host = urllib.parse.urlparse(base_url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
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
    return errors


def _check_case(case: Any, index: int) -> list[str]:
    if not isinstance(case, dict) or not case.get("id"):
        return [f"case #{index}: needs an 'id'"]
    cid, kind = case["id"], case.get("kind")
    if kind not in CASE_KINDS:
        return [f"case {cid}: kind must be one of {CASE_KINDS}"]
    errors = [] if case.get("prompt") else [f"case {cid}: 'prompt' is required"]
    if kind == "vision" and not case.get("image_path"):
        errors.append(f"case {cid}: vision cases need 'image_path'")
    if kind == "tool" and not (case.get("tool") and case.get("expect_tool")):
        errors.append(f"case {cid}: tool cases need 'tool' and 'expect_tool'")
    if kind != "tool" and not case.get("expect_any"):
        errors.append(f"case {cid}: needs 'expect_any' keywords to score the answer")
    return errors


def validate_spec(spec: dict) -> None:
    """Raise InvalidComparison listing every reason the spec is not a matched comparison."""
    errors: list[str] = []
    backends = spec.get("backends") or []
    if len(backends) < 2:
        errors.append("need at least two backends to compare")
    names = [b.get("name") for b in backends]
    if any(not n for n in names) or len(set(names)) != len(names):
        errors.append("every backend needs a unique 'name'")
    views = []
    for backend in backends:
        name = backend.get("name") or "?"
        if not backend.get("base_url") or not backend.get("model_id"):
            errors.append(f"{name}: 'base_url' and 'model_id' are required")
        elif not _is_loopback(backend["base_url"]):
            errors.append(f"{name}: base_url must be a loopback host (127.0.0.1, ::1, localhost)")
        view = _backend_view(spec, backend)
        errors.extend(_check_required(view, name))
        views.append((name, view))
    for key in MATCHED_KEYS:
        prints = {name: _fingerprint(view.get(key)) for name, view in views}
        if len(set(prints.values())) > 1:
            errors.append(f"backends differ on '{key}': {', '.join(sorted(prints))} are not matched")
    cases = spec.get("cases") or []
    if not cases:
        errors.append("need at least one case")
    ids = [c.get("id") for c in cases if isinstance(c, dict)]
    if len(set(ids)) != len(ids):
        errors.append("case ids must be unique")
    for index, case in enumerate(cases):
        errors.extend(_check_case(case, index))
    runs = spec.get("runs") or {}
    if int(runs.get("cold", 0)) < 1 or int(runs.get("warm", 0)) < 2:
        errors.append("runs must include at least 1 cold and 2 warm repetitions")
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


def _user_content(case: dict, spec_dir: Path) -> Any:
    if case["kind"] != "vision":
        return case["prompt"]
    image = (spec_dir / case["image_path"]).read_bytes()
    url = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    return [{"type": "text", "text": case["prompt"]}, {"type": "image_url", "image_url": {"url": url}}]


def build_request(spec: dict, backend: dict, case: dict, spec_dir: Path) -> dict:
    settings = _backend_view(spec, backend)["settings"]
    body = {
        "model": backend["model_id"],
        "messages": [{"role": "user", "content": _user_content(case, spec_dir)}],
        "temperature": settings["temperature"],
        "max_tokens": settings["max_tokens"],
        "stream": True,
    }
    if settings.get("seed") is not None:
        body["seed"] = settings["seed"]
    if case["kind"] == "tool":
        body["tools"] = [{"type": "function", "function": case["tool"]}]
    return body


def _read_stream(resp, started: float) -> tuple[float | None, str, dict]:
    ttft, text, calls = None, [], {}
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        choices = json.loads(data).get("choices") or [{}]
        delta = choices[0].get("delta") or {}
        if delta.get("content"):
            text.append(delta["content"])
        for tc in delta.get("tool_calls") or []:
            slot = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
            fn = tc.get("function") or {}
            slot["name"] += fn.get("name") or ""
            slot["arguments"] += fn.get("arguments") or ""
        if ttft is None and (delta.get("content") or delta.get("tool_calls")):
            ttft = time.perf_counter() - started
    return ttft, "".join(text), calls


def score(case: dict, text: str, calls: dict) -> tuple[bool, str]:
    if case["kind"] != "tool":
        hit = any(word.lower() in text.lower() for word in case["expect_any"])
        return hit, "" if hit else "answer missed every expected keyword"
    if len(calls) != 1:
        return False, f"expected exactly one tool call, got {len(calls)}"
    call = next(iter(calls.values()))
    if call["name"] != case["expect_tool"]:
        return False, f"called {call['name']!r}, expected {case['expect_tool']!r}"
    try:
        args = json.loads(call["arguments"] or "{}")
    except json.JSONDecodeError:
        return False, "tool arguments were not valid JSON"
    wrong = {k: v for k, v in (case.get("expect_args") or {}).items() if args.get(k) != v}
    return (not wrong), "" if not wrong else f"argument mismatch: {sorted(wrong)}"


def measure(spec: dict, backend: dict, case: dict, spec_dir: Path, phase: str, timeout: float) -> dict:
    row = {"backend": backend["name"], "case": case["id"], "kind": case["kind"], "phase": phase,
           "ok": False, "ttft_s": None, "total_s": None, "peak_rss_mb": None, "error": None}
    url = backend["base_url"].rstrip("/") + "/chat/completions"
    data = json.dumps(build_request(spec, backend, case, spec_dir)).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with _PeakRss(backend.get("server_pid")) as rss:
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ttft, text, calls = _read_stream(resp, started)
            row["total_s"] = round(time.perf_counter() - started, 4)
            row["ttft_s"] = None if ttft is None else round(ttft, 4)
            row["ok"], reason = score(case, text, calls)
            row["error"] = reason or None
        except (urllib.error.URLError, OSError, ValueError) as exc:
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
            with urllib.request.urlopen(models, timeout=2):
                return "restarted"
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)
    raise TimeoutError(f"{backend['name']} did not come back after restart")


def host_info() -> dict:
    return {"system": platform.system(), "machine": platform.machine(), "platform": platform.platform(),
            "apple_silicon": platform.system() == "Darwin" and platform.machine() == "arm64"}


def run(spec: dict, spec_dir: Path, timeout: float = 120.0) -> dict:
    validate_spec(spec)
    rows, cold_kind = [], {}
    for backend in spec["backends"]:
        for _ in range(int(spec["runs"]["cold"])):
            try:
                cold_kind[backend["name"]] = _restart(backend, timeout)
            except (OSError, subprocess.SubprocessError, TimeoutError) as exc:
                rows.extend({"backend": backend["name"], "case": c["id"], "kind": c["kind"], "phase": "cold",
                             "ok": False, "ttft_s": None, "total_s": None, "peak_rss_mb": None,
                             "error": f"restart failed: {exc}"} for c in spec["cases"])
                continue
            rows.extend(measure(spec, backend, case, spec_dir, "cold", timeout) for case in spec["cases"])
    # Warm rounds alternate backends so slow drift (thermal, background load) hits each side.
    for _ in range(int(spec["runs"]["warm"])):
        for backend in spec["backends"]:
            rows.extend(measure(spec, backend, case, spec_dir, "warm", timeout) for case in spec["cases"])
    return {
        "schema": SCHEMA_VERSION,
        "label": spec.get("label", ""),
        "host": host_info(),
        "matched": {key: _backend_view(spec, spec["backends"][0])[key] for key in MATCHED_KEYS},
        "cases_fingerprint": _fingerprint(spec["cases"]),
        "backends": [{"name": b["name"], "model_id": b["model_id"], "cold_kind": cold_kind.get(b["name"], "not_run")}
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
    for other in results[1:]:
        for key in ("schema", "matched", "cases_fingerprint", "baseline"):
            if _fingerprint(other.get(key)) != _fingerprint(first.get(key)):
                raise InvalidComparison(f"results differ on '{key}'; they are not a matched comparison")
        if other.get("host", {}).get("platform") != first.get("host", {}).get("platform"):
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
            "peak_rss_mb": max(rss) if rss else None,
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
        if cand["peak_rss_mb"] and base["peak_rss_mb"] and cand["peak_rss_mb"] > base["peak_rss_mb"]:
            notes.append(f"{name} is faster but used more peak memory than {baseline}")
            continue
        winners.append(name)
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
