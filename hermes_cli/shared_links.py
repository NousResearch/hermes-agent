"""Conversations this profile has shared publicly, across the plugins that publish them.

A sharing plugin keeps its own record of what it published; this module reads those records for
ONE profile home and acts on them through a per-provider adapter table, so Desktop can list every
shared link in one place and revoke several at once.

Two different removals, never confused:

- **revoke** deletes the remote copy at the provider. The ledger row stays, marked ``revoked``.
- **forget** drops the local record only. The link keeps working for anyone who has it.

Every action is per item: a provider that is offline (or refuses one item) fails that item, leaves
its record untouched and retryable, and does not stop the others. Recipients may already have saved
a copy; revoking the link cannot reach those, and the result says so.

Adapters
--------
``hermes-share`` (the catalog's Session Share plugin) records each secret GitHub gist in
``<profile home>/plugin-data/hermes-share/ledger.json`` (``{"version": 1, "shares": [...]}``, rows
keyed by ``gist_id``) and deletes through the user's own ``gh`` login. This adapter follows that
exact contract: it marks a revoked row the way the plugin's own ``/unshare`` does (``status`` +
``revoked``), so ``/share list`` and this inventory agree.

Last-checked results live beside the ledgers in ``<profile home>/shared_links.json``, keyed by
provider and remote id, so a plugin rewriting its ledger never loses them and they never leak into
another profile.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hermes_cli._subprocess_compat import windows_hide_flags

STATUS_FILE = "shared_links.json"
#: What revoking cannot undo: shown with every revoke result.
RECIPIENT_COPIES_NOTE = "Anyone who already opened a link may have saved a copy; revoking cannot remove those."

_GH_TIMEOUT = 30
#: Environment ``gh`` needs to find its own login; nothing else of this process reaches it.
_GH_ENV = (
    "PATH", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "SYSTEMROOT", "XDG_CONFIG_HOME",
    "GH_CONFIG_DIR", "GH_HOST", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy",
    "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR",
)
_GIST_ID = re.compile(r"[0-9a-fA-F]{8,64}")


class SharedLinkError(RuntimeError):
    """One provider action failed; the message is safe to show and the record was left as it was."""


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomic replace, 0600, matching how the sharing plugins write their own state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------- hermes-share (GitHub gists)


def _gh(args: list[str]) -> subprocess.CompletedProcess:
    exe = shutil.which("gh")
    if not exe:
        raise SharedLinkError("The GitHub CLI (gh) is not installed on this computer.")
    env = {k: v for k, v in os.environ.items() if k in _GH_ENV}
    env["GH_PROMPT_DISABLED"] = "1"
    try:
        return subprocess.run(
            [exe, *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=env, timeout=_GH_TIMEOUT, stdin=subprocess.DEVNULL, creationflags=windows_hide_flags(), check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SharedLinkError(f"GitHub did not answer ({type(exc).__name__}).") from exc


def _gh_detail(proc: subprocess.CompletedProcess) -> str:
    lines = [ln.strip() for ln in (proc.stderr or proc.stdout or "").splitlines() if ln.strip()]
    return lines[-1][:300] if lines else f"gh exited with {proc.returncode}"


@dataclass(frozen=True)
class _HermesShare:
    id: str = "hermes-share"
    title: str = "Session Share (GitHub gist)"
    audience: str = "anyone_with_link"

    def ledger(self, home: Path) -> Path:
        return home / "plugin-data" / self.id / "ledger.json"

    def installed(self, home: Path) -> bool:
        return (home / "plugins" / self.id).is_dir() or self.ledger(home).is_file()

    def _rows(self, home: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        doc = _read_json(self.ledger(home))
        return doc, [r for r in doc.get("shares") or [] if isinstance(r, dict) and r.get("gist_id")]

    def records(self, home: Path) -> list[dict[str, Any]]:
        _doc, rows = self._rows(home)
        return [
            {
                "remote_id": str(r["gist_id"]),
                "url": str(r.get("url") or ""),
                "created": r.get("created"),
                "status": "revoked" if r.get("status") == "revoked" else "shared",
                "revoked": r.get("revoked"),
                "sessions": len(r.get("sessions") or []),
                "files": len(r.get("files") or []),
                "shared_from": r.get("platform") or "local",
            }
            for r in rows
        ]

    def _rewrite(self, home: Path, change: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]) -> None:
        doc, _ = self._rows(home)
        raw = [r for r in doc.get("shares") or [] if isinstance(r, dict)]
        _write_json(self.ledger(home), {**doc, "version": doc.get("version", 1), "shares": change(raw)})

    def revoke(self, home: Path, remote_id: str) -> None:
        if not _GIST_ID.fullmatch(remote_id):
            raise SharedLinkError(f"not a gist id: {remote_id!r}")
        proc = _gh(["gist", "delete", remote_id, "--yes"])
        if proc.returncode != 0:
            raise SharedLinkError(f"GitHub refused or could not be reached: {_gh_detail(proc)}")
        when = _now()

        def mark(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            for row in rows:
                if row.get("gist_id") == remote_id:
                    row.update(status="revoked", revoked=when)
            return rows

        self._rewrite(home, mark)

    def verify(self, home: Path, remote_id: str) -> str:
        if not _GIST_ID.fullmatch(remote_id):
            raise SharedLinkError(f"not a gist id: {remote_id!r}")
        proc = _gh(["api", f"gists/{remote_id}", "--silent"])
        if proc.returncode == 0:
            return "live"
        if "HTTP 404" in (proc.stderr or ""):
            return "gone"
        raise SharedLinkError(f"Could not check with GitHub: {_gh_detail(proc)}")

    def forget(self, home: Path, remote_id: str) -> None:
        self._rewrite(home, lambda rows: [r for r in rows if r.get("gist_id") != remote_id])


#: Provider id -> adapter. Add a provider here when a sharing plugin with a revocable record exists.
PROVIDERS = {p.id: p for p in (_HermesShare(),)}


# ---------------------------------------------------------------- per-profile inventory


def _status_doc(home: Path) -> dict[str, Any]:
    doc = _read_json(home / STATUS_FILE)
    return doc if isinstance(doc.get("links"), dict) else {"version": 1, "links": {}}


def _key(provider: str, remote_id: str) -> str:
    return f"{provider}:{remote_id}"


def list_links(home: Path) -> dict[str, Any]:
    """Every shared link recorded under *home*, newest first, with its last check."""
    checks = _status_doc(home)["links"]
    links: list[dict[str, Any]] = []
    providers = []
    for adapter in PROVIDERS.values():
        providers.append({"id": adapter.id, "title": adapter.title, "installed": adapter.installed(home)})
        for rec in adapter.records(home):
            check = checks.get(_key(adapter.id, rec["remote_id"])) or {}
            links.append(
                {
                    **rec,
                    "provider": adapter.id,
                    "provider_title": adapter.title,
                    "audience": adapter.audience,
                    "verified_status": check.get("verified_status"),
                    "verified_at": check.get("verified_at"),
                    "last_error": check.get("last_error"),
                }
            )
    links.sort(key=lambda link: str(link.get("created") or ""), reverse=True)
    return {"links": links, "providers": providers, "recipient_copies_note": RECIPIENT_COPIES_NOTE}


def _apply(home: Path, items: Iterable[dict[str, Any]], act: Callable[[Any, str], dict[str, Any]]) -> list[dict]:
    """Run *act* per item; one failure is recorded on that item and never stops the rest."""
    doc = _status_doc(home)
    results: list[dict[str, Any]] = []
    for item in items:
        provider, remote_id = str(item.get("provider") or ""), str(item.get("remote_id") or "")
        adapter = PROVIDERS.get(provider)
        known = adapter is not None and any(r["remote_id"] == remote_id for r in adapter.records(home))
        entry = doc["links"].setdefault(_key(provider, remote_id), {}) if known else {}
        try:
            if not known:
                raise SharedLinkError("This link is not recorded for this profile; nothing was changed.")
            outcome = act(adapter, remote_id)
            entry.pop("last_error", None)
            entry.update({k: v for k, v in outcome.items() if k.startswith("verified_")})
            results.append({"provider": provider, "remote_id": remote_id, "ok": True, **outcome})
        except SharedLinkError as exc:
            if known:
                entry.update(last_error=str(exc), last_attempt=_now())
            results.append({"provider": provider, "remote_id": remote_id, "ok": False, "error": str(exc)})
    doc["links"] = {k: v for k, v in doc["links"].items() if v}
    _write_json(home / STATUS_FILE, doc)
    return results


def revoke(home: Path, items: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Delete each remote copy. Failures stay ``shared`` with ``last_error`` so a retry works."""

    def act(adapter: Any, remote_id: str) -> dict[str, Any]:
        adapter.revoke(home, remote_id)
        return {"status": "revoked", "verified_status": "gone", "verified_at": _now()}

    results = _apply(home, items, act)
    return {"results": results, "recipient_copies_note": RECIPIENT_COPIES_NOTE}


def verify(home: Path, items: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Ask each provider whether the link still opens; records ``live``/``gone`` and when."""

    def act(adapter: Any, remote_id: str) -> dict[str, Any]:
        return {"verified_status": adapter.verify(home, remote_id), "verified_at": _now()}

    return {"results": _apply(home, items, act)}


def forget(home: Path, items: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Drop local records only. The remote copy is not touched and keeps working."""
    items = list(items)

    def act(adapter: Any, remote_id: str) -> dict[str, Any]:
        adapter.forget(home, remote_id)
        return {"forgotten": True}

    results = _apply(home, items, act)
    doc = _status_doc(home)
    for r in results:
        if r["ok"]:
            doc["links"].pop(_key(r["provider"], r["remote_id"]), None)
    _write_json(home / STATUS_FILE, doc)
    return {"results": results}
