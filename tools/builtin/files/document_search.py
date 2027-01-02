"""Content search inside PDFs and Office documents for ``search_files``.

ripgrep skips binary files, so a content search over a folder of paperwork came
back empty while ``read_file`` could extract the very text being searched for
(#101427). This extracts the documents in scope with read_file's own extractor
and runs ripgrep itself over the extracted text, so the pattern means exactly
what it means for the ordinary search (same regex engine, linear time, killable
on the time budget), and reports line numbers that match ``read_file`` on the
same path: ``read_file(path, offset=<line>)`` opens the passage.

The shape follows Perplexity Computer's Projects workspace (Oct 2026 engineering
post "Building shared workspaces for people and agents"): parsed text is kept
outside the files, keyed by the source document's content hash, and agents search
it with their ordinary file tools instead of a semantic index; documents whose
text cannot be produced are named, never silently dropped.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional

from agent.redaction.cut import CONTEXT_CHARS, LONG_RUN_CHARS, seal
from tools import context as tool_interrupt
from tools.builtin.files.extract import (
    ANYDOC_EXTENSIONS, EXTRACTABLE_EXTENSIONS, ExtractionError, extract_document_bytes,
    is_extractable_document)
from tools.builtin.files.search import _bundled_rg, _pattern_has_regex_newline

logger = logging.getLogger(__name__)

# .ipynb is JSON text rg already reads; SQLite renders a schema dump, not prose.
SEARCHABLE_DOCUMENT_EXTENSIONS = frozenset(
    (EXTRACTABLE_EXTENSIONS | ANYDOC_EXTENSIONS) - {".ipynb", ".db", ".sqlite", ".sqlite3"})
MAX_SEARCH_DOCUMENTS = 50
MAX_SEARCH_DOCUMENT_BYTES = 20 * 1024 * 1024
SEARCH_BUDGET_SECONDS = 20.0
MAX_DOCUMENT_MATCHES = 50
_SNIPPET_RADIUS = 120
_HINT_MAX_FILES = 10
_SEAL_BYTES = 4 * (CONTEXT_CHARS + LONG_RUN_CHARS)
_PARTIAL_PDF_MARKS = ("[EXTRACTION COVERAGE WARNING:", "[NEEDS OCR:")  # read_file's own notes for unread pages
_CACHE_MAX_CHARS = 32_000_000
_CACHE_MAX_ENTRIES = 1024

# sha256(bytes) + path -> (text, error). The path is part of the key because the
# converter is chosen by extension and PDF coverage notes name the path; content in
# the key means an edited file is a new entry. Failures are cached too (a scanned PDF
# is not re-parsed on every search). In-memory only: extracted text is never persisted.
_cache: OrderedDict[str, tuple[str, str]] = OrderedDict()
_cache_chars = 0
_cache_lock = threading.Lock()


def _cached_extract(data: bytes, path: str) -> tuple[str, str]:
    global _cache_chars
    key = f"{hashlib.sha256(data).hexdigest()}\0{path}"
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit
    try:
        entry = (extract_document_bytes(data, path), "")
    except ExtractionError as exc:
        entry = ("", str(exc).split(". ")[0][:160] or "extraction failed")
    size = len(entry[0]) + len(entry[1])
    with _cache_lock:
        if key not in _cache and size <= _CACHE_MAX_CHARS:
            _cache[key] = entry
            _cache_chars += size
            while _cache_chars > _CACHE_MAX_CHARS or len(_cache) > _CACHE_MAX_ENTRIES:
                _, (old_text, old_error) = _cache.popitem(last=False)
                _cache_chars -= len(old_text) + len(old_error)
    return entry


def _host_rg(file_ops: Any) -> Optional[str]:
    """The ripgrep this host can run: the one the search tool resolves (pm's pinned copy first), when
    the search already runs here; for a remote backend, pm's copy, since the extracted text is here."""
    return _bundled_rg() or (file_ops.shell.resolve_command("rg") if file_ops.shell.host_fs else None)


def _glob_can_select_documents(file_glob: Optional[str]) -> bool:
    """False only when ``file_glob`` pins a literal extension no document has (``*.py``),
    so a narrowed code search skips the document walk; the glob itself is applied by
    the backend's own walk."""
    if (file_glob or "").startswith("!"):
        return True
    tail = (file_glob or "").replace("\\", "/").rsplit("/", 1)[-1]
    ext = re.search(r"\.([A-Za-z0-9]+)$", tail)
    return ext is None or f".{ext.group(1).lower()}" in SEARCHABLE_DOCUMENT_EXTENSIONS


def _stop_reason(deadline: float) -> str:
    if tool_interrupt.is_interrupted():
        return "interrupted"
    return "time budget reached" if time.monotonic() > deadline else ""


def _read_document(file_ops: Any, doc: str) -> tuple[str, str]:
    """``(text, why it is missing or partial)``. A failure stays with its document: an encrypted zip
    member or a sandbox that went away must not cost the hits in every other file."""
    try:
        raw = file_ops.read_file_bytes(doc, max_bytes=MAX_SEARCH_DOCUMENT_BYTES)
        if raw.error or raw.base64_content is None:
            return "", (raw.error or "unreadable").split(" (")[0]
        text, error = _cached_extract(base64.b64decode(raw.base64_content), doc)
    except Exception as exc:
        logger.debug("document read or extraction failed for %s", doc, exc_info=True)
        return "", f"read or extraction failed: {type(exc).__name__}"
    if not error and any(mark in text for mark in _PARTIAL_PDF_MARKS):
        error = "some pages have no readable text, only the others were searched"
    return text, error


def _extract_all(file_ops: Any, docs: list[str], deadline: float) -> tuple[dict[str, str], dict[str, str]]:
    """``(texts, skipped)``: extracted text per document, reason per unsearchable one."""
    texts: dict[str, str] = {}
    skipped: dict[str, str] = {}
    for doc in docs:
        if reason := _stop_reason(deadline):
            skipped[doc] = reason
        elif not is_extractable_document(doc):
            skipped[doc] = "converter unavailable (run `hermes pm repair`)"
        else:
            text, reason = _read_document(file_ops, doc)
            if text:
                texts[doc] = text
            if reason:
                skipped[doc] = reason
    return texts, skipped


def _rg_args(rg: str, pattern: str, output_mode: str) -> list[str]:
    mode = {"files_only": ["--files-with-matches"], "count": ["--count-matches", "--with-filename"]}
    args = [rg, "--no-config", "--hidden", "--no-ignore",
            *mode.get(output_mode, ["--json", "--max-count", str(MAX_DOCUMENT_MATCHES)])]
    if _pattern_has_regex_newline(pattern):
        args.append("--multiline")
    return [*args, "-e", pattern, "--"]


def _snippet(data: dict, body: bytes, hide: Callable[[str], str]) -> str:
    """The match with up to ``_SNIPPET_RADIUS`` bytes of its line either side. Sealed against the document
    text around it before hiding, or a cut (or a line of a key block) shows the rest of a secret."""
    line_start = data["absolute_offset"]
    line_end = line_start + len(data["lines"].get("text", "").encode("utf-8"))
    sub = (data.get("submatches") or [{}])[0]
    lo = max(line_start, line_start + sub.get("start", 0) - _SNIPPET_RADIUS)
    hi = min(line_end, line_start + sub.get("end", 0) + _SNIPPET_RADIUS)
    before, shown, after = (part.decode("utf-8", errors="ignore") for part in (
        body[max(0, lo - _SEAL_BYTES):lo], body[lo:hi], body[hi:hi + _SEAL_BYTES]))
    text = hide(seal(before, shown, after, hide)).replace("\n", " ").strip()
    return ("…" if lo > line_start else "") + text + ("…" if hi < line_end else "")


def _rg_over_texts(rg: str, texts: dict[str, str], pattern: str, output_mode: str,
                   timeout: float) -> dict[str, Any]:
    """Run rg over the extracted texts; ``{doc: [(line, snippet(hide))] | count | True}``."""
    # splitlines() is read_file's numbering; rg counts \n, so normalise to it.
    bodies = {doc: ("\n".join(text.splitlines()) + "\n").encode("utf-8", "replace") for doc, text in texts.items()}
    with tempfile.TemporaryDirectory(prefix="hermes-docsearch-") as tmp:
        by_name: dict[str, str] = {}
        for i, (doc, body) in enumerate(bodies.items()):
            name = f"{i:04d}.txt"
            by_name[name] = doc
            Path(tmp, name).write_bytes(body)
        proc = subprocess.run(
            [*_rg_args(rg, pattern, output_mode), tmp], stdin=subprocess.DEVNULL,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, check=False)
    if proc.returncode not in (0, 1):
        raise RuntimeError((proc.stderr or "ripgrep failed").strip().splitlines()[-1][:160])
    found: dict[str, Any] = {}
    for line in proc.stdout.splitlines():
        if output_mode == "files_only":
            found[by_name.get(os.path.basename(line), line)] = True
        elif output_mode == "count":
            path, _sep, count = line.rpartition(":")
            if count.isdigit():
                found[by_name.get(os.path.basename(path), path)] = int(count)
        else:
            event = json.loads(line)
            if event.get("type") == "match":
                data = event["data"]
                doc = by_name.get(os.path.basename(data["path"].get("text", "")))
                if doc:
                    found.setdefault(doc, []).append((data["line_number"], partial(_snippet, data, bodies[doc])))
    return found


def _format_hits(hits: dict[str, Any], output_mode: str,
                 redact: Callable[[str, str], str]) -> dict[str, Any]:
    out: dict[str, Any]
    if output_mode == "files_only":
        out = {"document_files": list(hits)}
        total = len(hits)
    elif output_mode == "count":
        out = {"document_counts": hits}
        total = sum(hits.values())
    else:
        rows: list[str] = []
        total, shown = sum(len(v) for v in hits.values()), 0
        for doc, found in hits.items():
            room = MAX_DOCUMENT_MATCHES - shown
            if room <= 0:
                break
            rows.append(doc)
            rows.extend(f"  {line_no}: {snippet(partial(redact, doc))}" for line_no, snippet in found[:room])
            shown += len(found[:room])
        out = {"document_matches": "\n".join(rows)}
    out["document_matches_note"] = (
        f"{total} match(es) in {len(hits)} PDF/Office document(s), searched in their "
        "extracted text (ripgrep cannot read these files). Format: path, then "
        "'<line>: <snippet>' rows; line numbers match read_file on that path, so "
        "read_file(path, offset=<line>) opens the passage."
        + (f" Showing at most {MAX_DOCUMENT_MATCHES}." if output_mode == "content"
           and total > MAX_DOCUMENT_MATCHES else ""))
    return out


def _not_searched(skipped: dict[str, str], more: bool, unlisted: bool = False) -> dict[str, str]:
    if not (skipped or more or unlisted):
        return {}
    parts = []
    if skipped:
        names = list(skipped)[:_HINT_MAX_FILES]
        reasons = sorted(set(skipped.values()))[:3]
        parts.append(
            f"{len(skipped)} document(s) in scope could NOT be fully searched "
            f"({'; '.join(reasons)}): {', '.join(names)}"
            + (" …" if len(skipped) > len(names) else "") + ".")
    if more:
        parts.append(
            f"More than {MAX_SEARCH_DOCUMENTS} documents are in scope; only the first "
            f"{MAX_SEARCH_DOCUMENTS} were searched. Narrow path or file_glob to reach the rest.")
    if unlisted:
        parts.append("Listing the documents in scope failed or did not finish, so some may be missing here.")
    parts.append("Do not conclude the text is absent from documents that were not searched.")
    return {"_documents_not_searched": " ".join(parts)}


def search_documents(file_ops: Any, path: str, pattern: str, file_glob: Optional[str],
                     output_mode: str, *, admit: Callable[[str], bool],
                     redact: Callable[[str, str], str]) -> dict:
    """Search the extracted text of documents under ``path``; return keys for the
    search_files result (empty dict when no document is in scope).

    ``admit`` is the read-block policy (credential/secret paths stay unsearched) and
    ``redact`` the same secret scrubber content matches get.
    """
    if not _glob_can_select_documents(file_glob):
        return {}
    try:
        candidates, more, unlisted = file_ops.searcher.list_documents(
            path, SEARCHABLE_DOCUMENT_EXTENSIONS, MAX_SEARCH_DOCUMENTS, file_glob)
    except Exception:
        logger.debug("document listing failed for %s", path, exc_info=True)
        return _not_searched({}, False, unlisted=True)
    docs = [d for d in candidates if admit(d)]
    if not docs:
        return _not_searched({}, more, unlisted)
    rg = _host_rg(file_ops)
    if rg is None:
        return _not_searched({d: "ripgrep is not installed on the Hermes host" for d in docs}, more, unlisted)

    deadline = time.monotonic() + SEARCH_BUDGET_SECONDS
    texts, skipped = _extract_all(file_ops, docs, deadline)
    out: dict[str, Any] = {}
    if texts and (reason := _stop_reason(deadline)):
        skipped.update(dict.fromkeys(texts, reason))
    elif texts:
        try:
            hits = _rg_over_texts(rg, texts, pattern, output_mode,
                                  timeout=max(1.0, deadline - time.monotonic()))
        except (subprocess.TimeoutExpired, RuntimeError, OSError, ValueError) as exc:
            reason = "time budget reached" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
            skipped.update(dict.fromkeys(texts, reason))
            hits = {}
        if hits:
            out.update(_format_hits(hits, output_mode, redact))
    out.update(_not_searched(skipped, more, unlisted))
    return out
