"""``hermes debug`` debug tools for Hermes Agent."""

import contextlib
import datetime
import gzip
import io
import json
import logging
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional

from hermes_constants import get_hermes_home
from hermes_cli.debug_redaction import redact_debug_support_text
from utils import atomic_json_write

logger = logging.getLogger(__name__)

# Prepended to upload-bound content when redaction is enabled so paste reviewers know.
_REDACTION_BANNER = (
    "[hermes debug share: log content redacted at upload time. "
    "run with --no-redact to disable]\n")
_PASTE_RS_URL = "https://paste.rs/"  # primary; dpaste.com is the fallback
_DPASTE_COM_URL = "https://dpaste.com/api/"
_USER_AGENT = "hermes-agent/debug-share"
_MAX_LOG_BYTES = 512_000  # per log file for upload (paste.rs caps at ~1 MB)
_AUTO_DELETE_SECONDS = 21600  # 6 hours

# Pending-deletion tracking: the gateway cron ticker calls ``_sweep_expired_pastes`` hourly and
# ``hermes debug`` sweeps on entry (CLI-only users). Replaced a fork-and-sleep subprocess that
# leaked ~20 MB per share.


_PENDING_LOCK_HOLDER = threading.local()


def _pending_file() -> Path:
    return get_hermes_home() / "pastes" / "pending.json"


def _load_pending() -> list[dict]:
    try:
        data = json.loads(_pending_file().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [e for e in data if isinstance(e, dict) and {"url", "expire_at"} <= e.keys()]


def _save_pending(entries: list[dict]) -> None:
    try:
        atomic_json_write(_pending_file(), entries)
    except OSError:
        pass  # non-fatal — worst case the user runs ``hermes debug delete`` manually


@contextlib.contextmanager
def _pending_lock():
    """Cross-process lock for pending.json read-modify-write (gateway sweep vs CLI/gateway share)."""
    from hermes_cli.auth import _file_lock
    path = _pending_file()
    with _file_lock(path.with_name(path.name + ".lock"), _PENDING_LOCK_HOLDER, 10.0,
                    f"Timed out waiting for the pending paste list lock ({path})"):
        yield


def _sweep_expired_pastes(now: Optional[float] = None) -> tuple[int, int]:
    """Synchronously DELETE pending pastes whose ``expire_at`` has passed → (deleted, remaining).

    Best-effort and silent: failed deletes stay pending for the next sweep, up to 24h past
    expiration (paste.rs GCs them eventually).
    """
    entries = _load_pending()
    if not entries:
        return (0, 0)
    current = time.time() if now is None else now
    reaped: set[str] = set()
    for entry in entries:
        try:
            expire_at = float(entry.get("expire_at", 0))
        except (TypeError, ValueError):
            continue  # malformed entries are dropped below
        if expire_at > current:
            continue
        try:
            gone = delete_paste(entry.get("url", ""))
        except Exception:
            gone = False  # network hiccup, 404 (already gone), ...
        if gone or expire_at + 86400 <= current:
            reaped.add(entry.get("url", ""))  # deleted, or given up on → count as reaped
    # DELETEs can take minutes; a share may have scheduled new pastes meanwhile, so
    # re-read under the lock and drop only what this sweep reaped (and malformed rows).
    with _pending_lock():
        latest = _load_pending()
        remaining = [e for e in latest if _keep_after_sweep(e, reaped, current)]
        if len(remaining) != len(latest):
            _save_pending(remaining)
    return (len(reaped), len(remaining))


def _keep_after_sweep(entry: dict, reaped: set[str], current: float) -> bool:
    try:
        expire_at = float(entry.get("expire_at", 0))
    except (TypeError, ValueError):
        return False
    # A URL re-scheduled during the sweep has a future expiry and must stay.
    return not (entry.get("url", "") in reaped and expire_at <= current)


def _best_effort_sweep_expired_pastes() -> None:
    """Pending-paste cleanup that never lets /debug fail offline."""
    with contextlib.suppress(Exception):
        _sweep_expired_pastes()


_PRIVACY_NOTICE = """\
⚠️  This uploads a debug SUMMARY to a PUBLIC paste service (anyone with the
    link can read it). The summary is built from an allowlist and contains:
  • Hermes, Python and OS versions, and the install kind
  • Names of connected platforms and configured built-in toolsets
  • Which config.yaml keys are set (key names only, never values)
  • Counts of warnings/errors by logger, exception class and HTTP status

It contains NO log lines, message text, user names/IDs, paths or config
values. Full (secret-redacted) logs are never sent to the public paste: use
`hermes debug share --nous` to send them to private Nous storage instead.

Pastes auto-delete after 6 hours. If paste.rs is unreachable the upload
falls back to dpaste.com, which keeps it for the --expire window
(default: 1 day) and CANNOT be deleted with `hermes debug delete`.

Use --local to view everything on this machine without uploading.
"""

_GATEWAY_PRIVACY_NOTICE = (
    "⚠️ **Privacy notice:** This uploads an allowlisted debug summary (versions, platform and "
    "toolset names, config key names, error counts) to a public paste service. It contains no "
    "log lines or message text; full logs go only to private storage via "
    "`hermes debug share --nous` from the CLI.\n"
    "Pastes auto-delete after 6 hours (dpaste.com fallback pastes: kept for "
    "1 day, cannot be deleted).")


def _extract_paste_id(url: str) -> Optional[str]:
    """Paste ID from a paste.rs URL (dpaste.com pastes have no deletable ID)."""
    url = url.strip().rstrip("/")
    for prefix in ("https://paste.rs/", "http://paste.rs/"):
        if url.startswith(prefix):
            return url[len(prefix):]
    return None


def _is_dpaste_url(url: str) -> bool:
    """Whether *url* is a dpaste.com paste (no unauthenticated delete exists for those)."""
    return url.strip().startswith(("https://dpaste.com/", "http://dpaste.com/"))


def delete_paste(url: str) -> bool:
    """Delete a paste.rs paste (the only service with unauthenticated DELETE). True on success."""
    paste_id = _extract_paste_id(url)
    if not paste_id:
        if _is_dpaste_url(url):
            raise ValueError(
                "Cannot delete: dpaste.com pastes cannot be deleted (anonymous "
                "uploads have no owner token); they expire on their own.  Got: " + url)
        raise ValueError(f"Cannot delete: only paste.rs URLs are supported.  Got: {url}")
    req = urllib.request.Request(f"{_PASTE_RS_URL}{paste_id}", method="DELETE",
                                 headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return 200 <= resp.status < 300


def _schedule_auto_delete(urls: list[str], delay_seconds: int = _AUTO_DELETE_SECONDS):
    """Record paste.rs *urls* for deletion ``delay_seconds`` from now (merged into pending.json)."""
    paste_rs_urls = [u for u in urls if _extract_paste_id(u)]
    if not paste_rs_urls:
        return
    try:
        with _pending_lock():
            # Dedupe by URL, keeping the later expire_at.
            by_url: dict[str, float] = {e["url"]: float(e["expire_at"]) for e in _load_pending()}
            expire_at = time.time() + delay_seconds
            for u in paste_rs_urls:
                by_url[u] = max(expire_at, by_url.get(u, 0.0))
            _save_pending([{"url": u, "expire_at": ts} for u, ts in by_url.items()])
    except (OSError, TimeoutError):
        # The pastes are already uploaded; a lock failure must not lose the share result.
        logger.debug("could not schedule auto-delete for %s", paste_rs_urls, exc_info=True)


def _post_paste(service: str, endpoint: str, body: bytes, content_type: str) -> str:
    """POST *body* to a paste service and return the paste URL it echoes back."""
    req = urllib.request.Request(endpoint, data=body, method="POST",
                                 headers={"Content-Type": content_type, "User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        url = resp.read().decode("utf-8").strip()
    if not url.startswith("http"):
        safe_response = redact_debug_support_text(url, max_chars=200)
        raise ValueError(f"Unexpected response from {service}: {safe_response}")
    return url


def _upload_paste_rs(content: str) -> str:
    return _post_paste("paste.rs", _PASTE_RS_URL, content.encode("utf-8"), "text/plain; charset=utf-8")


def _upload_dpaste_com(content: str, expiry_days: int = 1) -> str:
    boundary = "----HermesDebugBoundary9f3c"
    fields = (("content", content), ("syntax", "text"), ("expiry_days", str(expiry_days)))
    body = ("".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{n}"\r\n\r\n{v}\r\n'
                    for n, v in fields) + f"--{boundary}--\r\n").encode("utf-8")
    return _post_paste("dpaste.com", _DPASTE_COM_URL, body,
                       f"multipart/form-data; boundary={boundary}")


def upload_to_pastebin(content: str, expiry_days: int = 1) -> str:
    """Upload *content* to a paste service, trying paste.rs then dpaste.com.

    ``expiry_days`` applies only to the dpaste.com fallback (paste.rs pastes are
    swept after 6h); dpaste.com's minimum is 1 day and anonymous pastes cannot
    be deleted afterwards, so callers must not promise a shorter retention.
    """
    errors: list[str] = []
    for service, upload in (
        ("paste.rs", lambda: _upload_paste_rs(content)),
        ("dpaste.com", lambda: _upload_dpaste_com(content, expiry_days=expiry_days))):
        try:
            return upload()
        except Exception as exc:
            errors.append(f"{service}: {exc}")  # every caller scrubs the RuntimeError
    raise RuntimeError("Failed to upload to any paste service:\n  " + "\n  ".join(errors))


@dataclass
class LogSnapshot:
    """Single-read snapshot of a log file used by debug-share."""
    path: Optional[Path]
    tail_text: str
    full_text: Optional[str]


def _primary_log_path(log_name: str) -> Optional[Path]:
    """Where *log_name* would live if present. Doesn't check existence."""
    from hermes_cli.logs import log_file_path
    return log_file_path(log_name)  # update/handoff: the ROOT home's, whatever profile is active


# Logs written by a client process, invisible to a remote/docker/SSH backend running `debug
# share`; a bare "(file not found)" would read as "the app logged nothing" and misdirect triage.
_CLIENT_SIDE_LOGS = {
    "desktop": (
        "written by Hermes Desktop on the machine running the app, not by this "
        "backend. If the desktop connects to a remote/docker/SSH backend, collect "
        "it on that client machine")}


def _missing_log_note(log_name: str) -> str:
    """Explain a missing log instead of stating a bare absence."""
    reason = _CLIENT_SIDE_LOGS.get(log_name)
    if reason is None:
        return "(file not found)"
    primary = _primary_log_path(log_name)
    return f"(not on this host: {reason}{f' — expected at {primary}' if primary else ''})"


def _resolve_log_path(log_name: str) -> Optional[Path]:
    """First non-empty candidate for *log_name* (primary, then the .1 rotation), or None."""
    primary = _primary_log_path(log_name)
    if primary is None:
        return None
    for candidate in (primary, primary.parent / f"{primary.name}.1"):
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


def _read_tail_bytes(
    log_path: Path, size: int, max_bytes: int, tail_lines: int
) -> tuple[bytes, int, bool]:
    """Return a bounded tail, its file offset, and whether it starts on a line boundary."""
    with open(log_path, "rb") as f:
        if size <= max_bytes:
            return f.read(), 0, True
        chunk_size = 8192
        pos = size
        chunks: list[bytes] = []
        total = 0
        newline_count = 0
        while (pos > 0 and total < max_bytes * 2
               and (total < max_bytes or newline_count <= tail_lines + 1)):
            read_size = min(chunk_size, pos)
            pos -= read_size
            f.seek(pos)
            chunk = f.read(read_size)
            chunks.insert(0, chunk)
            total += len(chunk)
            newline_count += chunk.count(b"\n")
            chunk_size = min(chunk_size * 2, 65536)
        starts_on_boundary = True
        if pos > 0:
            f.seek(pos - 1)
            starts_on_boundary = f.read(1) == b"\n"
        return b"".join(chunks), pos, starts_on_boundary


def _truncate_complete_lines(text: str, max_bytes: int) -> tuple[str, bool]:
    """Keep at most the last ``max_bytes`` without publishing a partial first line."""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text, False
    cut = len(raw) - max_bytes
    on_boundary = raw[cut - 1:cut] == b"\n"
    kept = raw[cut:]
    if not on_boundary:
        kept = kept.split(b"\n", 1)[1] if b"\n" in kept else b""
    return kept.decode("utf-8", errors="replace"), True


def _capture_log_snapshot(
    log_name: str, *, tail_lines: int, max_bytes: int = _MAX_LOG_BYTES, redact: bool = True,
) -> LogSnapshot:
    """Capture a log once and derive the summary tail and full-log views from that single read
    (a rotation between two reads would make the report look newer than the uploaded log)."""
    log_path = _resolve_log_path(log_name)
    if log_path is None:
        primary = _primary_log_path(log_name)
        tail = "(file empty)" if primary and primary.exists() else _missing_log_note(log_name)
        return LogSnapshot(path=None, tail_text=tail, full_text=None)

    try:
        size = log_path.stat().st_size
        if size == 0:  # truncated between _resolve_log_path and stat
            return LogSnapshot(path=log_path, tail_text="(file empty)", full_text=None)
        raw, start_offset, starts_on_boundary = _read_tail_bytes(
            log_path, size, max_bytes, tail_lines
        )
        all_text = raw.decode("utf-8", errors="replace")
        if redact:
            # The support scrub needs the complete logical field before either
            # the summary-line cap or full-log byte cap can remove its key.
            all_text = redact_debug_support_text(all_text)
        if start_offset and not starts_on_boundary:
            all_text = all_text.split("\n", 1)[1] if "\n" in all_text else ""
        tail_text = "".join(all_text.splitlines(keepends=True)[-tail_lines:]).rstrip("\n")
        full_text, capped = _truncate_complete_lines(all_text, max_bytes)
        truncated = capped or size > max_bytes
        if truncated:
            full_text = f"[... truncated — showing last ~{max_bytes // 1024}KB ...]\n{full_text}"
        return LogSnapshot(path=log_path, tail_text=tail_text, full_text=full_text)
    except Exception as exc:
        error = redact_debug_support_text(exc)
        return LogSnapshot(path=log_path, tail_text=f"(error reading: {error})", full_text=None)


# Logs the debug report tails, in output order. ``agent`` gets the full ``--lines`` budget;
# the rest are capped at 100 lines. Every log but ``errors`` is also uploaded in full.
_REPORT_LOGS = ("agent", "errors", "gateway", "gui", "desktop", "update", "handoff")
_FULL_LOGS = ("agent", "gateway", "gui", "desktop", "update", "handoff")


def _tail_budget(name: str, log_lines: int) -> int:
    return log_lines if name == "agent" else min(log_lines, 100)


def _capture_default_log_snapshots(
    log_lines: int, *, redact: bool = True) -> dict[str, LogSnapshot]:
    """Capture all logs used by debug-share exactly once."""
    return {
        name: _capture_log_snapshot(name, tail_lines=_tail_budget(name, log_lines), redact=redact)
        for name in _REPORT_LOGS}


# ``redirect_stdout`` rebinds the process-wide ``sys.stdout``, so two concurrent dumps (one gateway
# serving several profiles, or overlapping dashboard debug-share calls) would write into each
# other's buffers. Captures are serialized, and each one only keeps its own thread's writes.
_DUMP_CAPTURE_LOCK = threading.Lock()


class _ThreadStdoutCapture(io.TextIOBase):
    """``sys.stdout`` stand-in that buffers writes from the capturing thread only and passes every
    other thread's output through to the stream it replaced."""

    def __init__(self, passthrough):
        self._owner = threading.get_ident()
        self._buffer = io.StringIO()
        self._passthrough = passthrough

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        if threading.get_ident() == self._owner:
            return self._buffer.write(text)
        return self._passthrough.write(text)

    def flush(self) -> None:
        if threading.get_ident() != self._owner:
            self._passthrough.flush()

    def getvalue(self) -> str:
        return self._buffer.getvalue()


def _capture_dump(redact: bool = True) -> str:
    """Run ``hermes dump`` and return its stdout, force-redacted unless *redact* is False: the dump
    is upload-bound and quotes config values (e.g. ``fallback_providers``), so URL credentials are
    redacted too, as in the uploaded logs. Safe to call from concurrent threads."""
    from hermes_cli.dump import run_dump
    with _DUMP_CAPTURE_LOCK:
        capture = _ThreadStdoutCapture(sys.stdout)
        with contextlib.redirect_stdout(capture), contextlib.suppress(SystemExit):
            run_dump(SimpleNamespace(show_keys=False))
    text = capture.getvalue()
    return redact_debug_support_text(text) if redact else text


def collect_debug_report(
    *, log_lines: int = 200, dump_text: str = "",
    log_snapshots: Optional[dict[str, LogSnapshot]] = None) -> str:
    """Build the summary debug report (system dump + log tails) as upload-ready text.

    ``dump_text`` is pre-captured dump output; when empty, ``hermes dump`` is run internally.
    """
    buf = io.StringIO()
    buf.write(dump_text or _capture_dump())
    if log_snapshots is None:
        log_snapshots = _capture_default_log_snapshots(log_lines)
    # In-process sanitiser heal counters: populated only inside a process that ran agent turns
    # (gateway /debug share); a fresh CLI's errors.log tail carries the same escalation lines.
    with contextlib.suppress(Exception):
        # See #96870.
        from agent.agent_runtime_helpers import get_sanitizer_heal_stats
        heal_stats = get_sanitizer_heal_stats()
        if heal_stats:
            buf.write("\n\n--- transcript sanitiser heal counters ---\n")
            for sess, st in sorted(heal_stats.items()):
                buf.write(f"session {sess}: {st['heal_events']} heal events, "
                          f"{st['messages_healed']} messages healed, escalated={st['escalated']}\n")
    buf.write("\n")
    from hermes_cli.logs import LOG_FILES
    for name in _REPORT_LOGS:
        snap = log_snapshots.get(name)
        if snap is None:
            continue
        filename = LOG_FILES.get(name, f"{name}.log")
        buf.write(f"\n--- {filename} (last {_tail_budget(name, log_lines)} lines) ---\n"
                  f"{snap.tail_text}\n")
    return buf.getvalue()


# Nous-S3 envelope format id; the discord-support viewer keys off it.
_NOUS_BUNDLE_FORMAT = "hermes-debug-share/1"


def collect_share_bundle(log_lines: int = 200, redact: bool = True) -> dict[str, str]:
    """Collect the debug report + full logs as a label→text mapping.

    The dump header is prepended to each full log so every file is self-contained, and the
    redaction banner is prepended when ``redact`` is True.
    """
    dump_text = _capture_dump(redact=redact)
    log_snapshots = _capture_default_log_snapshots(log_lines, redact=redact)
    report = collect_debug_report(log_lines=log_lines, dump_text=dump_text,
                                  log_snapshots=log_snapshots)
    banner = _REDACTION_BANNER if redact else ""
    bundle: dict[str, str] = {"report": banner + report}
    from hermes_cli.logs import LOG_FILES
    for name in _FULL_LOGS:
        if full := log_snapshots[name].full_text:
            filename = LOG_FILES.get(name, f"{name}.log")
            bundle[filename] = banner + dump_text + f"\n\n--- full {filename} ---\n" + full
    return bundle


def build_nous_bundle(bundle: dict[str, str], redact: bool = True) -> bytes:
    """Gzip a :func:`collect_share_bundle` mapping into the Nous envelope (shape parsed by the
    discord-support viewer — keep it stable)."""
    envelope = {"format": _NOUS_BUNDLE_FORMAT, "redacted": bool(redact),
                "created": datetime.datetime.now(datetime.UTC).isoformat(),
                "files": bundle}
    return gzip.compress(json.dumps(envelope).encode("utf-8"))


@dataclass
class DebugShareResult:
    """Outcome of a ``debug share`` upload, so non-CLI callers can render real links."""
    urls: dict  # label -> paste URL (e.g. {"Report": "...", "agent.log": "..."})
    failures: list  # human-readable "label: error" strings for optional uploads
    redacted: bool  # whether force-mode redaction was applied before upload
    auto_delete_seconds: int  # how long until the pastes auto-delete (paste.rs only;
    # dpaste.com fallbacks outlive this and cannot be deleted)
    report: str = ""  # the summary report text (kept for local fallback)


def build_debug_share(
        *, log_lines: int = 200, expiry: int = 1, redact: bool = True) -> DebugShareResult:
    """Upload the allowlisted public summary and return its URL.

    Backs the CLI ``hermes debug share`` (the System page's ``POST /api/ops/debug-share`` sends
    to Nous through :func:`share_debug_bundle_to_nous` instead). The public paste never carries
    log text (#46006), so ``redact`` has nothing to act on here and the result
    always reports ``redacted=True``; full logs go only through ``--nous``. Blocking network I/O —
    callers inside an event loop must run it in a worker thread.
    """
    from hermes_cli.debug_summary import collect_public_summary
    del redact  # the summary is allowlisted; there is no free text to redact or leave raw
    _best_effort_sweep_expired_pastes()
    report = collect_public_summary(log_lines=log_lines)
    # Required: raises so callers can fall back to --local.
    urls = {"Report": upload_to_pastebin(report, expiry_days=expiry)}
    _schedule_auto_delete(list(urls.values()))
    return DebugShareResult(urls=urls, failures=[], redacted=True,
                            auto_delete_seconds=_AUTO_DELETE_SECONDS, report=report)


@dataclass(frozen=True)
class NousShareResult:
    """Outcome of a ``--nous`` upload: what support needs to find the bundle."""
    view_url: Optional[str]  # staff-only viewer link (Google-login gated)
    upload_id: Optional[str]  # reference id to quote when no view URL came back
    expires_at: Optional[str]  # ISO timestamp of the 14-day auto-delete


def share_debug_bundle_to_nous(*, log_lines: int = 200, redact: bool = True) -> NousShareResult:
    """Collect the report + full logs and upload them to Nous-internal storage.

    Shared by ``hermes debug share --nous`` and the Desktop / dashboard System page
    (``POST /api/ops/debug-share``), so both send the same bundle. Raises on any upload failure
    and on a response that names neither a view URL nor an id (support could not find it).
    Blocking network I/O; callers inside an event loop run it in a worker thread.
    """
    from hermes_cli.diagnostics_upload import share_to_nous
    _best_effort_sweep_expired_pastes()
    bundle = collect_share_bundle(log_lines=log_lines, redact=redact)
    if redact:
        logger.info("hermes debug share --nous: applied force-mode redaction before upload")
    res = share_to_nous(build_nous_bundle(bundle, redact=redact))
    result = NousShareResult(view_url=res.get("viewUrl") or res.get("view_url"),
                             upload_id=res.get("id"),
                             expires_at=res.get("expiresAt") or res.get("expires_at"))
    if not result.view_url and not result.upload_id:
        raise RuntimeError("upload succeeded but returned no view URL or id")
    return result


def _confirm_upload(args) -> bool:
    """Gate the actual upload: ``--yes`` proceeds unprompted, else ask an interactive [y/N]."""
    if bool(getattr(args, "yes", False)):
        return True
    if not sys.stdin.isatty():
        print("ERROR: Non-interactive mode requires --yes to confirm upload.\n"
              "       This prevents accidental exposure of personal data.\n"
              "       Use --local to view the report without uploading.", file=sys.stderr)
        sys.exit(1)
    try:
        answer = input("Upload debug report? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer in ("y", "yes"):
        return True
    print("Aborted.")
    return False


def run_debug_share(args):
    """Collect debug report + full logs, upload each, print URLs."""
    log_lines = getattr(args, "lines", 200)
    expiry = getattr(args, "expire", 1)
    redact = not getattr(args, "no_redact", False)

    if getattr(args, "local", False):
        # Same collector as the upload path so the output matches exactly; no network I/O.
        _best_effort_sweep_expired_pastes()
        print("Collecting debug report...")
        bundle = collect_share_bundle(log_lines=log_lines, redact=redact)
        print(bundle["report"])
        for title, label in (
            ("FULL agent.log", "agent.log"),
            ("FULL gateway.log", "gateway.log"),
            ("FULL gui.log", "gui.log"),
            ("FULL desktop.log", "desktop.log"),
            ("FULL update.log", "update.log"),
            ("FULL desktop-update-handoff.log", "desktop-update-handoff.log"),
        ):
            body = bundle.get(label)
            if body:
                print(f"\n\n{'=' * 60}")
                print(title)
                print(f"{'=' * 60}\n")
                print(body)
        return

    if getattr(args, "nous", False):
        return _run_debug_share_nous(args, log_lines=log_lines, redact=redact)
    print(_PRIVACY_NOTICE)
    if not redact:
        print("Note: --no-redact only affects --nous; the public summary never carries log text.\n")
    if not _confirm_upload(args):
        return
    print("Collecting debug summary...\nUploading...")
    try:
        result = build_debug_share(log_lines=log_lines, expiry=expiry, redact=redact)
    except RuntimeError as exc:
        print(f"\nUpload failed: {redact_debug_support_text(exc)}", file=sys.stderr)
        print("\nRun `hermes debug share --local` to print the report instead.\n")
        sys.exit(1)
    label_width = max(len(k) for k in result.urls)
    print("\nDebug summary uploaded:")
    for label, url in result.urls.items():
        print(f"  {label:<{label_width}}  {url}")
    if result.failures:
        print(f"\n  (failed to upload: {', '.join(result.failures)})")
    dpaste_urls = [u for u in result.urls.values() if _is_dpaste_url(u)]
    if dpaste_urls:
        print(f"\n⏱  paste.rs pastes will auto-delete in "
              f"{result.auto_delete_seconds // 3600} hours.")
        print(f"⚠️  {len(dpaste_urls)} of {len(result.urls)} upload(s) fell back to "
              f"dpaste.com: those pastes stay public for {expiry} day(s) and CANNOT be "
              "deleted with `hermes debug delete`.\n"
              "\nShare these links with the Hermes team for support.")
        print(_FULL_LOGS_HINT)
    else:
        print(f"\n⏱  Pastes will auto-delete in {result.auto_delete_seconds // 3600} hours.\n"
              "To delete now:  hermes debug delete <url>\n"
              "\nShare these links with the Hermes team for support.")
        print(_FULL_LOGS_HINT)


_FULL_LOGS_HINT = ("If support needs the full logs, run `hermes debug share --nous` "
                   "(private Nous storage, not a public paste).")


_NOUS_PRIVACY_NOTICE = """\
⚠️  --nous: This uploads your debug bundle to Nous-INTERNAL storage (AWS S3),
    NOT a public paste service. The following is included:
  • System info (OS, Python/Hermes version, provider, which API keys are
    configured — NOT the actual keys)
  • Full agent.log, gateway.log, and desktop.log (up to 512 KB each — likely
    contains conversation content, tool outputs, and file paths), plus
    update.log and desktop-update-handoff.log when present (update/hand-off
    output — the root cause of update failures)

  • The bundle is viewable only by Nous staff (and allowlisted Discord mods)
    via a Google-login-gated viewer.
  • It is NOT a public paste — there is no public URL to the contents.
  • It auto-deletes after 14 days.
"""


def run_debug_slash(cmd_original: str = "") -> None:
    """The classic CLI / TUI ``/debug [upload|nous [upload]|local]``: uploads only on ``upload``.

    Bare ``/debug`` / ``/debug nous`` print the privacy notice and upload nothing; adding
    ``upload`` sends to the public paste (or Nous-internal storage with ``nous``); ``local``
    renders to stdout and wins over everything else (never touches the network).
    """
    words = {w.lower() for w in cmd_original.split()[1:]}
    local = "local" in words
    nous = "nous" in words and not local
    if not local and ("upload" not in words or words - {"upload", "nous"}):
        # The notice must come BEFORE anything leaves the machine: a bare /debug is a request
        # for the report, not consent to publish it (#94876). Only `upload` [+ `nous`] consents,
        # so a refusal that contains the word (`/debug do not upload`) is not consent.
        print(_NOUS_PRIVACY_NOTICE if nous else _PRIVACY_NOTICE)
        print(f"Nothing was uploaded. Run `/debug {'nous upload' if nous else 'upload'}` to upload, "
              "or `/debug local` to view the report without uploading.")
        return
    # The explicit `upload` word is the consent (yes=True); input() would hang in prompt_toolkit.
    run_debug_share(SimpleNamespace(lines=200, expire=1, local=local, nous=nous, yes=True))


def _run_debug_share_nous(args, *, log_lines: int, redact: bool) -> None:
    """``hermes debug share --nous``: gzip the same bundle into the Nous envelope → Nous-S3."""
    print(_NOUS_PRIVACY_NOTICE)
    if not _confirm_upload(args):
        return
    if not redact:
        print("⚠️  --no-redact is set: secrets in your logs will NOT be redacted before upload.\n")
    print("Collecting debug report...\nUploading to Nous diagnostics storage...")
    try:
        res = share_debug_bundle_to_nous(log_lines=log_lines, redact=redact)
    except Exception as exc:
        from pm.network import edge_block

        error = redact_debug_support_text(exc)
        cause = edge_block(exc) or "The Nous diagnostics service may be unavailable or not yet provisioned"
        print(f"\nNous upload failed: {error}\n\n{cause}.\n"
              "Run `hermes debug share --local` to print the report instead, "
              "or `hermes debug share` to upload to a public paste service.\n", file=sys.stderr)
        sys.exit(1)
    print("\nDebug bundle uploaded to Nous (private):")
    print(f"  View URL  {res.view_url}" if res.view_url
          else f"  (no view URL returned; upload id: {res.upload_id})")
    print(f"\n⏱  Auto-deletes at {res.expires_at} (14-day retention)." if res.expires_at
          else "\n⏱  Auto-deletes after 14 days.")
    print("\nShare this private link with the Nous team — only Nous staff "
          "(via Google login) can open it.\n"
          "\nPick up the discussion in:\n"
          "  GitHub Issues        https://github.com/NousResearch/hermes-agent/issues\n"
          "  Nous Portal Support  https://portal.nousresearch.com/help\n"
          "  Discord              https://discord.gg/NousResearch")


def run_debug_delete(args):
    """Delete one or more paste URLs uploaded by /debug."""
    urls = getattr(args, "urls", [])
    if not urls:
        print("Usage: hermes debug delete <url> [<url> ...]\n"
              "  Deletes paste.rs pastes uploaded by 'hermes debug share'.")
        return
    for url in urls:
        try:
            if delete_paste(url):
                print(f"  ✓ Deleted: {url}")
            else:
                print(
                    "  ✗ Failed to delete: "
                    f"{redact_debug_support_text(url)} (unexpected response)"
                )
        except ValueError as exc:
            print(f"  ✗ {redact_debug_support_text(exc)}")
        except Exception as exc:
            safe_url = redact_debug_support_text(url)
            print(f"  ✗ Could not delete {safe_url}: {redact_debug_support_text(exc)}")


def run_debug(args):
    """Route debug subcommands (sweeping expired pastes opportunistically on every call)."""
    _best_effort_sweep_expired_pastes()
    handler = {"share": run_debug_share, "delete": run_debug_delete, "verbose": run_debug_verbose}.get(
        getattr(args, "debug_command", None))
    if handler is None:
        print(_DEBUG_USAGE)
    else:
        handler(args)


_DEBUG_USAGE = """\
Usage: hermes debug <command>

Commands:
  share    Upload an allowlisted debug summary to a public paste (full logs: --nous)
  delete   Delete a previously uploaded paste
  verbose  Show verbose config, session, tools, and memory info

Options (share):
  --lines N    Log lines per file in the --nous / --local report (default: 200)
  --expire N   dpaste.com fallback retention in days (default: 1)
  --local      Print report locally instead of uploading
  --nous       Upload to Nous-internal storage (private, staff-only,
               auto-deletes in 14 days) instead of a public paste
  --no-redact  Disable secret redaction of --nous / --local logs (default: redact)

Options (delete):
  <url> ...    One or more paste URLs to delete

Options (verbose):
  --sections   Comma-separated sections: config,providers,tools,memory,session"""


# ---------------------------------------------------------------------------
# Verbose output for --verbose flag
# ---------------------------------------------------------------------------

_MISSING = object()


def run_debug_verbose(args):
    """Print verbose diagnostic report to stdout."""
    sections_str = getattr(args, "sections", None)
    if sections_str:
        sections = [s.strip() for s in sections_str.split(",") if s.strip()]
        invalid = [s for s in sections if s not in _VERBOSE_SECTION_RENDERERS]
        if invalid:
            print(f"Unknown sections: {', '.join(invalid)}")
            print(f"Valid sections: {', '.join(_VERBOSE_SECTION_RENDERERS)}")
            return
    else:
        sections = None
    print(format_verbose(sections=sections))


def format_verbose(sections: Optional[list[str]] = None) -> str:
    """Generate structured verbose output for specified sections.

    Args:
        sections: List of sections to include (default: all, in renderer order).
                  Options: config, providers, tools, memory, session.

    Returns:
        Formatted verbose report string.
    """
    if sections is None:
        sections = list(_VERBOSE_SECTION_RENDERERS)
    lines = ["=" * 60, "HERMES AGENT VERBOSE REPORT", "=" * 60, ""]
    for section in sections:
        renderer = _VERBOSE_SECTION_RENDERERS.get(section)
        if renderer is not None:
            lines.extend(renderer())
    return "\n".join(lines)


def _verbose_config() -> list[str]:
    lines = ["── Config ──"]
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
        keys = ["model.provider", "model.default", "display.skin", "terminal.backend", "plugins.enabled"]
        for k in keys:
            parts = k.split(".")
            val = cfg
            for p in parts:
                if isinstance(val, dict) and p in val:
                    val = val[p]
                else:
                    val = _MISSING
                    break
            if val is _MISSING:
                lines.append(f"  {k}: (not set)")
            elif isinstance(val, dict):
                lines.append(f"  {k}: (mapping)")
            else:
                lines.append(f"  {k}: {val}")
    except Exception as e:
        lines.append(f"  (error reading config: {e})")
    lines.append("")
    return lines


def _verbose_providers() -> list[str]:
    lines = ["── Providers ──"]
    try:
        import os
        providers = []
        for env_var in ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY",
                        "GOOGLE_API_KEY", "DEEPSEEK_API_KEY", "AWS_ACCESS_KEY_ID"]:
            val = os.getenv(env_var, "")
            status = "✓ configured" if val else "✗ not set"
            providers.append(f"  {env_var}: {status}")
        lines.extend(sorted(providers))
    except Exception as e:
        lines.append(f"  (error: {e})")
    lines.append("")
    return lines


def _verbose_tools() -> list[str]:
    lines = ["── Tools ──"]
    try:
        from tools.schemas import get_all_tool_names
        tools = get_all_tool_names()
        lines.append(f"  Total registered: {len(tools)}")
        if tools:
            names = ', '.join(sorted(tools)[:20])
            lines.append(f"  Names: {names}")
            if len(tools) > 20:
                lines.append(f"  ... and {len(tools) - 20} more")
    except Exception as e:
        lines.append(f"  (error: {e})")
    lines.append("")
    return lines


def _verbose_memory() -> list[str]:
    lines = ["── Memory ──"]
    try:
        from tools.memory_tool import get_memory_dir
        mem_dir = get_memory_dir()
        if mem_dir.exists():
            docs = sorted(
                p.name for p in mem_dir.iterdir()
                if p.is_file() and p.name.lower().endswith(".md")
            )
            lines.append(f"  Memory files: {len(docs)}")
            if docs:
                lines.append(f"  Documents: {', '.join(docs)}")
        else:
            lines.append("  No memory store found")
    except Exception as e:
        lines.append(f"  (error: {e})")
    lines.append("")
    return lines


def _verbose_session() -> list[str]:
    lines = ["── Session ──"]
    try:
        from hermes_constants import get_hermes_home
        from persistence_assembly import open_persistence_reader
        home = get_hermes_home()
        if not (home / "state.db").exists():
            lines.append("  Total sessions: 0 (no session store)")
        else:
            with open_persistence_reader(home) as store:
                total = store.sessions.count_sessions()
            lines.append(f"  Total sessions: {total}")
    except Exception as e:
        lines.append(f"  (error reading sessions: {e})")
    lines.append("")
    return lines


# Ordered renderer mapping: single source of truth for default output, --sections validation,
# and the derived VERBOSE_SECTIONS compatibility set.
_VERBOSE_SECTION_RENDERERS: dict[str, Callable[[], list[str]]] = {
    "config": _verbose_config,
    "providers": _verbose_providers,
    "tools": _verbose_tools,
    "memory": _verbose_memory,
    "session": _verbose_session,
}

VERBOSE_SECTIONS = frozenset(_VERBOSE_SECTION_RENDERERS)
