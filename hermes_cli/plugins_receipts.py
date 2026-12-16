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
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from hermes_cli.plugins_provenance import ProvenanceClass, plugins_provenance

RECEIPT_VERSION = 1
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SCP_RE = re.compile(r"^(?:[^@/]+@)?([^:/]+):(.+)$")


def canonical_origin(source: object) -> Optional[str]:
    """``host/owner/repo`` for a remote Git source, lowercased host, no credentials, scheme or
    ``.git``; None for local paths and anything unparseable (not portable across machines)."""
    if not isinstance(source, str) or not source.strip():
        return None
    source = source.strip()
    if source.startswith("file:") or source.startswith(("/", ".", "~")) or re.match(r"^[A-Za-z]:[\\/]", source):
        return None
    if "://" in source:
        parts = urlsplit(source)
        host, path = (parts.hostname or "").lower(), parts.path
    elif match := _SCP_RE.match(source):
        host, path = match.group(1).lower(), match.group(2)
    else:
        return None
    path = path.strip("/").removesuffix(".git")
    return f"{host}/{path}" if host and path else None


def _public_url(source: str) -> str:
    """The source with any ``user:token@`` userinfo removed, so a receipt never carries it."""
    if "://" not in source:
        return source
    parts = urlsplit(source)
    netloc = parts.hostname or ""
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    return parts._replace(netloc=netloc).geturl()


def export_receipts(plugins_dir: Path, enabled: Optional[set]) -> dict:
    """Receipts for every Hermes-tracked Git install under *plugins_dir*."""
    out = []
    for prov in plugins_provenance(plugins_dir):
        row = prov.row or {}
        source = row.get("source")
        if prov.klass is not ProvenanceClass.GIT or not isinstance(source, str) or canonical_origin(source) is None:
            continue
        catalog = row.get("catalog")
        catalog = catalog if isinstance(catalog, dict) else {}
        out.append({
            "name": prov.name,
            "origin": _public_url(source),
            "revision": row.get("revision") if isinstance(row.get("revision"), str) else None,
            "pinned": row.get("pinned") is True,
            "catalog_name": catalog.get("name") if isinstance(catalog.get("name"), str) else None,
            "scope": "enabled" if enabled and prov.name in enabled else "installed",
        })
    return {"version": RECEIPT_VERSION, "plugins": out}


@dataclass
class RestoreStep:
    name: str
    action: str
    detail: str
    receipt: dict


def _clean_receipt(raw: object) -> Optional[dict]:
    """The whitelisted identity fields of one receipt; None when malformed. Unknown keys
    (settings, grants, tokens) are dropped, never applied."""
    if not isinstance(raw, dict):
        return None
    name, origin, revision = raw.get("name"), raw.get("origin"), raw.get("revision")
    if not isinstance(name, str) or not _NAME_RE.match(name) or not isinstance(origin, str):
        return None
    if canonical_origin(origin) is None:
        return None
    if "://" in origin and urlsplit(origin).password is not None:
        return None
    if revision is not None and not (isinstance(revision, str) and _SHA_RE.match(revision.lower())):
        return None
    return {
        "name": name, "origin": origin, "revision": revision.lower() if revision else None,
        "pinned": raw.get("pinned") is True and revision is not None,
        "catalog_name": raw.get("catalog_name") if isinstance(raw.get("catalog_name"), str) else None,
        "scope": "enabled" if raw.get("scope") == "enabled" else "installed",
    }


def _local_step(receipt: dict, prov) -> RestoreStep:
    name, want = receipt["name"], canonical_origin(receipt["origin"])
    row = prov.row or {}
    have = canonical_origin(row.get("source") or prov.origin_url or "")
    if prov.klass is not ProvenanceClass.GIT or have is None:
        return RestoreStep(name, "conflict", f"a local {prov.klass.value} plugin already uses this name", receipt)
    if have != want:
        return RestoreStep(name, "conflict", f"installed here from {have}, receipt names {want}", receipt)
    local_rev = row.get("revision")
    if receipt["revision"] and local_rev and receipt["revision"] != str(local_rev).lower():
        return RestoreStep(name, "revision_differs",
                           f"same origin; local {str(local_rev)[:8]}, receipt {receipt['revision'][:8]}: kept", receipt)
    return RestoreStep(name, "match", "already installed from the same origin", receipt)


def plan_restore(doc: object, plugins_dir: Path) -> list[RestoreStep]:
    """Reconcile a receipt document with this machine's install records. Pure: no writes."""
    raw_list = doc.get("plugins") if isinstance(doc, dict) and doc.get("version") == RECEIPT_VERSION else None
    if not isinstance(raw_list, list):
        raise ValueError(f"not a version {RECEIPT_VERSION} plugin receipt document")
    local = {prov.name: prov for prov in plugins_provenance(plugins_dir)}
    cleaned = [(raw, _clean_receipt(raw)) for raw in raw_list]
    origins: dict[str, set] = {}
    for _raw, receipt in cleaned:
        if receipt:
            origins.setdefault(receipt["name"], set()).add(canonical_origin(receipt["origin"]))
    steps: list[RestoreStep] = []
    seen: set = set()
    for raw, receipt in cleaned:
        if receipt is None:
            label = raw.get("name") if isinstance(raw, dict) and isinstance(raw.get("name"), str) else "?"
            steps.append(RestoreStep(label, "skipped", "malformed or non-portable receipt", {}))
        elif len(origins[receipt["name"]]) > 1:
            steps.append(RestoreStep(receipt["name"], "conflict", "receipts claim this name from different origins", receipt))
        elif receipt["name"] in seen:
            continue
        elif receipt["name"] in local:
            steps.append(_local_step(receipt, local[receipt["name"]]))
        else:
            steps.append(RestoreStep(receipt["name"], "install", f"not installed here; from {receipt['origin']}", receipt))
        seen.add(receipt["name"])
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
    normal install path (its own consent prompts). Returns 1 when any conflict was refused."""
    from hermes_cli.plugins_cmd import _plugins_dir

    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        steps = plan_restore(doc, _plugins_dir())
    except (OSError, ValueError) as exc:
        print(f"Cannot read plugin receipts: {exc}")
        return 2
    for step in steps:
        print(f"  {step.action:<16} {step.name:<28} {step.detail}")
    installs = [s for s in steps if s.action == "install"]
    if not apply:
        print(f"Plan only: {len(installs)} to install. Re-run with --apply to install them "
              "(each asks its own consent; nothing is enabled or granted without asking).")
    else:
        from hermes_cli.plugins_cmd import PluginOperationError
        from hermes_cli.plugins_cmd_install import cmd_install

        for step in installs:
            receipt = step.receipt
            print(f"Installing {step.name} from {receipt['origin']} (wanted scope: {receipt['scope']})")
            try:
                # Always the receipt's origin, never its catalog name: a receipt cannot redirect an
                # install to a different source than the one it names.
                cmd_install(receipt["origin"], ref=receipt["revision"] if receipt["pinned"] else None)
            except (PluginOperationError, SystemExit) as exc:
                print(f"  {step.name}: {exc}")
    return 1 if any(s.action == "conflict" for s in steps) else 0
