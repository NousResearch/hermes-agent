"""DuckDuckGo search + page extraction via the optional ``ddgs`` package (no key). ``is_available()``
reflects package importability; the plugin registers either way so ``hermes tools`` can offer to
install it. Isolation: ``ddgs``/``primp`` can block inside native code while holding the GIL, so a
thread-pool ``future.result(timeout=…)`` cap can never fire and Ctrl+C/SIGTERM freeze the process —
each search runs in a disposable child process the parent can terminate/kill. Extract is a plain
sync call (``DDGS().extract(url, fmt=…)``, one URL per call in ddgs 9.x) run in a thread by the
extract dispatcher, which bounds it with the shared ``web.extract_timeout`` cap.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import logging
import os
import subprocess
import sys
import time
from typing import Any, Dict, Optional

from plugins.web._common import (
    BaseWebSearchProvider, document, extract_fail, page_error, run_extract, search_fail, search_ok, setup_schema,
    title_hit,
)

logger = logging.getLogger(__name__)

# Hard wall-clock cap per search: ``DDGS(timeout=…)`` only bounds individual HTTP requests;
# ddgs's multi-engine retry loop has no overall cap, so a rate-limited response could
# otherwise hang the shared agent loop indefinitely.
# Enforce a hard cap here by killing a disposable worker process (#68096).
_SEARCH_TIMEOUT_SECS = 30
_POLL_INTERVAL_SECS = 0.1  # parent stdout / interrupt-flag poll cadence
_TERMINATE_GRACE_SECS = 1.0  # wait after terminate() before escalating to kill()
_test_hook: Optional[str] = None  # test-only hook forwarded to the child (see _search_worker.py)
_last_worker_proc: Optional[subprocess.Popen] = None  # last worker Popen (test reap checks)


class _SearchInterrupted(Exception):
    """Raised when tools.context.is_interrupted() trips during a search wait."""


def _run_ddgs_search(query: str, safe_limit: int) -> list[dict[str, Any]]:
    """Blocking ddgs query → normalized hits (module-level: the child worker imports it,
    tests patch it for in-process runs).

    ``DDGS(timeout=…)`` bounds each individual HTTP request; the overall wall-clock cap is enforced by the
    parent via process timeout (#68096).
    """
    from ddgs import DDGS  # type: ignore
    results: list[dict[str, Any]] = []
    with DDGS(timeout=10) as client:
        for i, hit in enumerate(client.text(query, max_results=safe_limit)):
            if i >= safe_limit:
                break
            results.append(title_hit(str(hit.get("title", "")), str(hit.get("href") or hit.get("url") or ""), str(hit.get("body", "")), i + 1))
    return results


def _plugins_path_entry() -> str:
    """``sys.path`` entry that makes ``import plugins`` work in the child (live package
    location first; correct for source checkouts and site-packages)."""
    try:
        import plugins as plugins_pkg
        if pkg_file := getattr(plugins_pkg, "__file__", None):
            return os.path.dirname(os.path.dirname(os.path.abspath(pkg_file)))
    except Exception:
        pass
    return os.path.abspath(os.path.join(__file__, *([os.pardir] * 4)))


def _terminate_and_reap(proc: Optional[subprocess.Popen], *, grace: float = _TERMINATE_GRACE_SECS) -> None:
    """Terminate a worker, escalate to kill, and wait so no orphan remains. Does not close
    the parent's pipe ends — closing stdout while another thread is blocked in ``read()``
    deadlocks on some platforms; the caller drains first."""
    if proc is None:
        return
    alive = False

    def _wait_until_dead() -> bool:
        deadline = time.monotonic() + grace
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        return proc.poll() is not None

    try:
        for escalate in (proc.terminate, proc.kill):
            if proc.poll() is None:
                escalate()
                alive = not _wait_until_dead()
        if alive:
            logger.warning("DDGS worker pid=%s did not exit after kill", proc.pid)
    except Exception as exc:
        logger.debug("DDGS worker reap error: %s", exc)


def _spawn_worker(env: dict[str, str]) -> subprocess.Popen:
    """Start ``_search_worker.py`` as a script with ``plugins`` importable. Running as a
    script puts ``plugins/web/ddgs/`` on ``sys.path[0]``, breaking ``import plugins...``,
    so the real package location is prepended to PYTHONPATH."""

    # pm store PATH: the worker runs under the STORE python, whose third-party
    # imports (ddgs/primp) arrive via the launcher-composed PYTHONPATH. The
    # sanitizer strips Hermes-owned entries (cross-version protection); this
    # worker is the SAME interpreter, so merge the ambient PYTHONPATH back in.
    _ambient_pp = os.environ.get("PYTHONPATH")
    if _ambient_pp:
        _current = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            _ambient_pp + os.pathsep + _current if _current else _ambient_pp
        )
    child_pythonpath = env.get("PYTHONPATH", "")
    path_entry = _plugins_path_entry()
    if path_entry and path_entry not in child_pythonpath.split(os.pathsep):
        env["PYTHONPATH"] = path_entry + os.pathsep + child_pythonpath if child_pythonpath else path_entry
    worker_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_search_worker.py")
    # Own process group/session. The 30 s cap terminates then kills the worker's pid only, not its group.
    # detached-spawn: ok — awaited under a 30 s cap that kills the worker; an owner killed mid-search leaves it running until that search returns (unbounded if primp hangs)
    extra_kwargs: dict[str, Any] = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
    # stdin/stdout/stderr stay explicit keyword args so scripts/check_subprocess_stdin.py sees them
    # (TUI gateway inherits stdin). stderr=DEVNULL: a chatty child would deadlock a stdout-only drain.
    return subprocess.Popen(
        [sys.executable, worker_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env=env, text=True, encoding="utf-8", errors="replace", **extra_kwargs,
    )


def _parse_envelope(raw: str, proc: subprocess.Popen) -> list[dict[str, Any]]:
    """Decode the worker's stdout envelope; raise ``RuntimeError`` on any malformed shape."""
    raw = raw.strip()
    if not raw:
        raise RuntimeError(f"DDGS worker exited without a result (code={proc.poll()})")
    try:
        envelope = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"DDGS worker returned invalid JSON: {raw[:200]!r}") from exc
    if not isinstance(envelope, dict):
        raise RuntimeError(f"DDGS worker returned an invalid envelope: {envelope!r}")
    if not envelope.get("ok"):
        raise RuntimeError(str(envelope.get("error") or "DDGS worker failed"))
    results = envelope.get("results") or []
    if not isinstance(results, list):
        raise RuntimeError("DDGS worker returned non-list results")
    return results


def _run_ddgs_search_bounded(query: str, safe_limit: int) -> list[dict[str, Any]]:
    """Run ``_run_ddgs_search`` in a disposable process with a hard deadline. The parent
    never joins a child that may be in native code holding *its* GIL — it polls a
    communicator thread and, on timeout/interrupt, kills the OS process.
    Raises ``TimeoutError``, ``_SearchInterrupted``, or ``RuntimeError``."""
    from tools.context import is_interrupted  # lazy: keep plugin import light
    from terminal_backends.local import _sanitize_subprocess_env
    global _last_worker_proc
    request: dict[str, Any] = {"query": query, "safe_limit": safe_limit}
    env = _sanitize_subprocess_env(dict(os.environ))
    if _test_hook:
        request["test_hook"] = _test_hook
        env["HERMES_DDGS_ALLOW_TEST_HOOKS"] = "1"
    proc = _last_worker_proc = _spawn_worker(env)
    # ``communicate`` runs in a side thread so the parent can poll interrupt /
    # deadline without blocking; killing the child unblocks it.
    pool = cf.ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(proc.communicate, json.dumps(request))
    interrupted, done, raw = False, False, ""
    try:
        deadline = time.monotonic() + _SEARCH_TIMEOUT_SECS
        while not done and not (interrupted := is_interrupted()) and (remaining := deadline - time.monotonic()) > 0:
            try:
                raw, done = fut.result(timeout=min(_POLL_INTERVAL_SECS, remaining))[0] or "", True
            except cf.TimeoutError:
                pass
    finally:
        _terminate_and_reap(proc)
        # After kill, communicate should return promptly; don't block forever.
        if not fut.done():
            try:
                raw = raw or fut.result(timeout=_TERMINATE_GRACE_SECS)[0] or ""
            except Exception:
                pass
        pool.shutdown(wait=False, cancel_futures=True)
    if interrupted:
        raise _SearchInterrupted("DuckDuckGo search interrupted")
    if not done:
        raise TimeoutError(f"DuckDuckGo search timed out after {_SEARCH_TIMEOUT_SECS}s")
    return _parse_envelope(raw, proc)


_DDGS_FORMATS = {
    "markdown": "text_markdown",
    "text_markdown": "text_markdown",
    "text_plain": "text_plain",
    "text_rich": "text_rich",
    "text": "text",
    "content": "content",
}


def _ddgs_format(value: Any) -> str:
    """Map hermes's ``format`` kwarg (``markdown`` / None) onto a ddgs ``fmt``.

    Unknown values (``html`` included) fall back to ``text_markdown`` — ddgs itself
    also falls back to markdown for an unrecognised fmt, and ``text`` (raw HTML) is
    not what hermes's markdown-oriented callers expect.
    """
    key = str(value or "").strip().lower()
    return _DDGS_FORMATS.get(key, "text_markdown")


def _as_text(value: Any) -> str:
    """ddgs returns ``bytes`` for ``fmt="content"``; decode it instead of str()-ing a repr."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value or "")


class DDGSWebSearchProvider(BaseWebSearchProvider):
    """DuckDuckGo HTML-scrape search + extract provider (no API key; DDG rate-limits
    server-side). ddgs search errors surface as ``{"success": False, "error": ...}``;
    extract failures are per-URL ``error`` entries, never raised."""

    NAME = "ddgs"
    DISPLAY_NAME = "DuckDuckGo (ddgs)"
    EXTRACT = True

    def is_available(self) -> bool:
        """True when ``ddgs`` is importable. Must NOT do network I/O — runs at
        tool-registration time and on every ``hermes tools`` paint."""
        try:
            import ddgs
            return True
        except ImportError:
            return False

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        """Run the search in a disposable child with a hard wall-clock timeout so a
        hung native ``primp`` call cannot freeze the Hermes process.

        See #36776, #68096.
        """
        if not self.is_available():
            return search_fail("ddgs package is not installed — run `pip install ddgs`")
        try:
            # max(1, …): defensive cap in case the package ignores its max_results hint.
            web_results = _run_ddgs_search_bounded(query, max(1, int(limit)))
        except TimeoutError:
            logger.warning("DDGS search timed out after %ds for query: %r", _SEARCH_TIMEOUT_SECS, query)
            return search_fail(
                f"DuckDuckGo search timed out after {_SEARCH_TIMEOUT_SECS}s — "
                "DuckDuckGo may be rate-limiting or slow. Try again later or switch to a different search provider."
            )
        except _SearchInterrupted:
            logger.info("DDGS search interrupted for query: %r", query)
            return search_fail("DuckDuckGo search interrupted")
        except Exception as exc:
            logger.warning("DDGS search error: %s", exc)
            return search_fail(f"DuckDuckGo search failed: {exc}")
        logger.info("DDGS search '%s': %d results (limit %d)", query, len(web_results), limit)
        return search_ok(web_results)

    def extract(self, urls: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        """Extract page content from *urls* via ``ddgs`` (one URL per ``extract()`` call).

        ``ddgs`` 9.x returns ``{"url", "content"}`` per URL and raises
        ``DDGSException`` on non-200; there is no batch call. Each URL is
        normalized to the shared ``document()`` shape, and a per-URL failure
        becomes an ``error`` entry naming only the exception class (the full
        detail stays in the log — vendor text must not reach the model).
        """
        fmt = _ddgs_format(kwargs.get("format"))

        def _body() -> list[dict[str, Any]]:
            results: list[dict[str, Any]] = []
            try:
                from ddgs import DDGS  # type: ignore
            except ImportError:
                return extract_fail(urls, "ddgs package is not installed — run `pip install ddgs`")
            logger.info("DDGS extract: %d URL(s) (fmt=%s)", len(urls), fmt)
            try:
                with DDGS() as client:
                    for url in urls:
                        try:
                            raw = client.extract(url, fmt=fmt)
                        except Exception as exc:  # ddgs raises DDGSException on non-200
                            logger.warning("DDGS extract error for %s: %s", url, exc)
                            results.append(page_error(url, f"DuckDuckGo extract failed: {type(exc).__name__}"))
                            continue
                        if not isinstance(raw, dict):
                            logger.warning("DDGS extract returned %s for %s", type(raw).__name__, url)
                            results.append(page_error(url, f"DuckDuckGo extract returned unexpected {type(raw).__name__}"))
                            continue
                        content = _as_text(raw.get("content"))
                        results.append(document(str(raw.get("url") or url), str(raw.get("title") or ""), content, source_url=url))
            except Exception as exc:  # client init/exit failure fails the URLs not yet handled
                logger.warning("DDGS extract error: %s", exc)
                results.extend(page_error(u, f"DuckDuckGo extract failed: {type(exc).__name__}") for u in urls[len(results):])
            return results

        # verbatim_value_error=False keeps run_extract's fallback from echoing raw exception text.
        return run_extract("DuckDuckGo", logger, urls, _body, verbatim_value_error=False)

    def get_setup_schema(self) -> dict[str, Any]:
        # post_setup triggers `_run_post_setup("ddgs")` so the package gets pip-installed on first pick.
        return setup_schema(
            "DuckDuckGo (ddgs)", "free · no key · search + extract",
            "Search + extract via the ddgs Python package — no API key", post_setup="ddgs",
        )
