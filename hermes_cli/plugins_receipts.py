"""Portable plugin install receipts: export from one machine, reconcile on another.

A receipt carries only reviewed package identity: name, origin, revision, pin and catalog
membership, plus the desired scope (``enabled`` or ``installed``). It never carries secrets,
settings, granted capabilities or dependency consents: a restore installs through the normal
``hermes plugins install`` path, which asks every consent question afresh.

Reconciliation against the local install records (:func:`plugins_provenance`):

  match            same name, same origin, same revision  -> nothing to do (no second activation)
  revision_differs same name, same origin, other revision -> kept as installed, reported
  conflict         same name, a different origin (or an untracked local dir), or two
                   receipts claiming one name from different origins     -> refused
  install          not installed here                     -> installed on ``--apply`` only
  skipped          not portable (local path source, malformed row)
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from hermes_cli.plugins_provenance import ProvenanceClass, plugins_provenance, subdir_install_state

RECEIPT_VERSION = 1
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*")


def _valid_path(path: str) -> bool:
    return all(part not in (".", "..") and re.fullmatch(r"[A-Za-z0-9._-]+", part) for part in path.split("/"))


def _public_url(source: object, *, exporting: bool = False) -> Optional[str]:
    """Allow portable Git remotes only. A fragment names a plugin subdirectory, not arbitrary data."""
    if not isinstance(source, str) or not source.isascii() or not source.isprintable() or "?" in source:
        return None
    if source.startswith("git@"):
        host, sep, path = source[4:].partition(":")
        if not sep or not _HOST.fullmatch(host):
            return None
        source = f"ssh://git@{host}/{path}"
    if not source.startswith(("https://", "ssh://")):
        return None
    try:
        parts = urlsplit(source)
        host, port = parts.hostname, parts.port
    except ValueError:
        return None
    if not host or not _HOST.fullmatch(host) or port == 0:
        return None
    if parts.scheme == "ssh":
        if parts.username not in (None, "git") or parts.password is not None:
            return None
    elif parts.username is not None and not exporting:
        return None
    if not _valid_path(parts.path.removeprefix("/")) or (parts.fragment and not _valid_path(parts.fragment)):
        return None
    user = "git@" if parts.scheme == "ssh" and parts.username else ""
    authority = f"{user}{host}:{port}" if port else user + host
    return parts._replace(netloc=authority).geturl()


def canonical_origin(source: object) -> Optional[str]:
    """Compare equivalent SSH/HTTPS spellings, retaining explicit ports and package subdirectories."""
    public = _public_url(source, exporting=True)
    if not public:
        return None
    parts = urlsplit(public)
    subdir = f"#{parts.fragment}" if parts.fragment else ""
    return parts.netloc.removeprefix("git@") + parts.path.removesuffix(".git") + subdir


def export_receipts(plugins_dir: Path, enabled: Optional[set]) -> dict:
    """Receipts for every Hermes-tracked Git install under *plugins_dir*."""
    from hermes_cli.plugins_cmd import _default_on
    from hermes_cli.plugins_discovery import _get_disabled_plugins
    from providers import _plugin_disabled

    disabled = _get_disabled_plugins()
    out = []
    for prov in plugins_provenance(plugins_dir):
        row = prov.row or {}
        source = _public_url(row.get("source"), exporting=True)
        if not source or (prov.klass is not ProvenanceClass.GIT and subdir_install_state(prov) is None):
            continue
        catalog = row.get("catalog")
        catalog = catalog if isinstance(catalog, dict) else {}
        active = prov.name in (enabled or ()) and prov.name not in disabled
        if _default_on(prov.path, "user"):
            active = not _plugin_disabled(prov.path)
        item = _clean_receipt({
            "name": prov.name,
            "origin": source,
            "revision": row.get("revision") if isinstance(row.get("revision"), str) else None,
            "pinned": row.get("pinned") is True,
            "catalog_name": catalog.get("name") if isinstance(catalog.get("name"), str) else None,
            "scope": "enabled" if active else "installed",
        })
        if item:
            out.append(asdict(item))
    return {"version": RECEIPT_VERSION, "plugins": out}


@dataclass(frozen=True)
class PluginReceipt:
    name: str
    origin: str
    revision: Optional[str]
    pinned: bool
    catalog_name: Optional[str]
    scope: str


@dataclass(frozen=True)
class RestoreStep:
    name: str
    action: str
    detail: str
    receipt: Optional[PluginReceipt] = None


def _clean_receipt(raw: object) -> Optional[PluginReceipt]:
    """The whitelisted identity fields of one receipt; None when malformed. Unknown keys
    (settings, grants, tokens) are dropped, never applied."""
    if not isinstance(raw, dict):
        return None
    name, origin, revision = raw.get("name"), raw.get("origin"), raw.get("revision")
    origin = _public_url(origin)
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name) or not origin:
        return None
    if revision is not None and not (isinstance(revision, str) and _SHA_RE.fullmatch(revision.lower())):
        return None
    catalog = raw.get("catalog_name")
    return PluginReceipt(
        name=name, origin=origin, revision=revision.lower() if revision else None,
        pinned=raw.get("pinned") is True and revision is not None,
        catalog_name=catalog if isinstance(catalog, str) and _NAME_RE.fullmatch(catalog) else None,
        scope="enabled" if raw.get("scope") == "enabled" else "installed",
    )


def _local_step(receipt: PluginReceipt, prov) -> RestoreStep:
    name, want = receipt.name, canonical_origin(receipt.origin)
    row = prov.row or {}
    have = canonical_origin(row.get("source") or prov.origin_url or "")
    # A subdirectory install has no .git: its installer-recorded tree digest vouches for the revision.
    subdir = subdir_install_state(prov) if prov.klass is not ProvenanceClass.GIT else None
    if (prov.klass is not ProvenanceClass.GIT and subdir is None) or have is None:
        return RestoreStep(name, "conflict", f"a local {prov.klass.value} plugin already uses this name", receipt)
    if have != want:
        return RestoreStep(name, "conflict", f"installed here from {have}, receipt names {want}", receipt)
    if subdir == "modified":
        return RestoreStep(name, "revision_differs", "same origin; plugin files changed since install: kept", receipt)
    local_rev = row.get("revision") if subdir != "unrecorded" else None
    if not receipt.revision or not isinstance(local_rev, str) or not _SHA_RE.fullmatch(local_rev.lower()):
        return RestoreStep(name, "revision_differs", "same origin; revision unknown: kept", receipt)
    if receipt.revision != local_rev.lower():
        return RestoreStep(name, "revision_differs",
                           f"same origin; local {str(local_rev)[:8]}, receipt {receipt.revision[:8]}: kept", receipt)
    return RestoreStep(name, "match", "already installed from the same origin", receipt)


def plan_restore(doc: object, plugins_dir: Path) -> list[RestoreStep]:
    """Reconcile a receipt document with this machine's install records. Pure: no writes."""
    if not isinstance(doc, dict) or type(doc.get("version")) is not int or doc["version"] != RECEIPT_VERSION:
        raise ValueError(f"not a version {RECEIPT_VERSION} plugin receipt document")
    if not isinstance(doc.get("plugins"), list):
        raise ValueError("plugin receipts must contain a plugins list")
    raw_list = doc["plugins"]
    local = {prov.name: prov for prov in plugins_provenance(plugins_dir)}
    cleaned = [(raw, _clean_receipt(raw)) for raw in raw_list]
    identities: dict[str, set] = {}
    for _raw, receipt in cleaned:
        if receipt:
            identity = (canonical_origin(receipt.origin), receipt.revision, receipt.scope, receipt.pinned)
            identities.setdefault(receipt.name, set()).add(identity)
    steps: list[RestoreStep] = []
    seen: set = set()
    for raw, receipt in cleaned:
        if receipt is None:
            label = raw.get("name") if isinstance(raw, dict) else None
            label = label if isinstance(label, str) and _NAME_RE.fullmatch(label) else "?"
            steps.append(RestoreStep(label, "skipped", "malformed or non-portable receipt"))
        elif len(identities[receipt.name]) > 1:
            steps.append(RestoreStep(receipt.name, "conflict", "receipts disagree on the source, revision or scope", receipt))
        elif receipt.name in seen:
            continue
        elif receipt.name in local:
            steps.append(_local_step(receipt, local[receipt.name]))
        elif not receipt.revision:
            steps.append(RestoreStep(receipt.name, "conflict", "missing revision; review and install manually", receipt))
        else:
            pin = "pinned" if receipt.pinned else "unpinned"
            detail = f"from {receipt.origin} at {receipt.revision} ({pin}, source scope: {receipt.scope})"
            steps.append(RestoreStep(receipt.name, "install", detail, receipt))
        if receipt is not None:
            seen.add(receipt.name)
    return steps


def cmd_receipts_export(output: Optional[str]) -> None:
    from hermes_cli.plugins_cmd import _plugins_dir
    from hermes_cli.plugins_discovery import _get_enabled_plugins

    text = json.dumps(export_receipts(_plugins_dir(), _get_enabled_plugins()), indent=2) + "\n"
    if output:
        Path(output).write_text(text, encoding="utf-8")
        print(f"Wrote plugin receipts to {output}")
    else:
        print(text, end="")


def cmd_receipts_restore(path: str, apply: bool = False) -> int:
    """Print the reconciliation plan; with *apply*, install each ``install`` step through the
    normal install path (its own consent prompts). Returns 1 when any conflict was refused or any
    install failed, 130 when interrupted."""
    from hermes_cli.plugins_cmd import _plugins_dir
    from hermes_cli.plugins_cmd_install import install_receipt

    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        steps = plan_restore(doc, _plugins_dir())
    except (OSError, ValueError) as exc:
        print(f"Cannot read plugin receipts: {exc}")
        return 2
    for step in steps:
        print(f"  {step.action:<16} {step.name:<28} {step.detail}")
    installs = [(s.name, s.receipt) for s in steps if s.action == "install" and s.receipt is not None]
    conflicts = any(s.action == "conflict" for s in steps)
    if not apply:
        print(f"Plan only: {len(installs)} to install.")
        if installs:
            print("Review the sources and revisions before using --apply. Source scope is informational only.")
        return 1 if conflicts else 0
    done: list[str] = []
    for index, (name, receipt) in enumerate(installs):
        try:
            ok = install_receipt(receipt)
        except KeyboardInterrupt:
            left = [n for n, _r in installs[index:]]
            print(f"\nRestore interrupted; not installed (or not finished): {', '.join(left)}. "
                  f"Installed: {', '.join(done) or 'none'}.")
            return 130
        if ok:
            done.append(name)
    failed = [n for n, _r in installs if n not in done]
    print(f"Installed {len(done)} of {len(installs)}"
          + (f"; not installed: {', '.join(failed)}." if failed else "."))
    return 1 if conflicts or failed else 0
