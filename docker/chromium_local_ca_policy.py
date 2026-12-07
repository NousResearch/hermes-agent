#!/usr/bin/env python3
"""Make Chromium trust the CAs this host added locally, as the system store already does.

A hosted sandbox can route HTTPS through an egress proxy that re-signs every certificate with its own
root (Azure Container Apps sandboxes install it as ``/usr/local/share/ca-certificates/adc-proxy-ca.crt``).
``update-ca-certificates`` puts it in ``/etc/ssl/certs``, so curl and Python verify, but Chromium on Linux
reads only its own NSS store and fails every page with ``ERR_CERT_AUTHORITY_INVALID``. Chrome's
``CACertificates`` policy adds trust anchors without NSS tooling, so this writes one policy file per
browser the image ships, listing every certificate under the local CA folder, and removes it when that
folder is empty. Run as root by ``docker/stage2-hook.sh`` on every boot (the folder is the host's, and
can change between boots). Stdlib only: it runs before any Hermes environment is selected.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
import sys
from pathlib import Path

LOCAL_CA_DIR = Path("/usr/local/share/ca-certificates")
# Chrome for Testing (the pinned build) and the distro chromium of the -desktop tags.
POLICY_DIRS = (
    Path("/etc/opt/chrome_for_testing/policies/managed"),
    Path("/etc/chromium/policies/managed"),
)
POLICY_NAME = "hermes-local-ca.json"

_PEM = re.compile(r"-----BEGIN CERTIFICATE-----(.+?)-----END CERTIFICATE-----", re.DOTALL)


def local_certificates(ca_dir: Path) -> list[str]:
    """Base64 DER of every PEM certificate under ``ca_dir``, in a stable order, without duplicates."""
    found: list[str] = []
    for path in sorted(ca_dir.rglob("*.crt")) if ca_dir.is_dir() else ():
        try:
            text = path.read_text(encoding="ascii", errors="ignore")
        except OSError:
            continue
        for body in _PEM.findall(text):
            der = "".join(body.split())
            try:
                base64.b64decode(der, validate=True)
            except (binascii.Error, ValueError):
                continue
            if der not in found:
                found.append(der)
    return found


def write_policies(ca_dir: Path = LOCAL_CA_DIR, policy_dirs: tuple[Path, ...] = POLICY_DIRS) -> int:
    """Write (or remove) the policy in each of ``policy_dirs``; returns how many certificates it lists."""
    certificates = local_certificates(ca_dir)
    for policy_dir in policy_dirs:
        policy = policy_dir / POLICY_NAME
        if not certificates:
            policy.unlink(missing_ok=True)
            continue
        policy_dir.mkdir(parents=True, exist_ok=True)
        staged = policy.with_suffix(".tmp")
        staged.write_text(json.dumps({"CACertificates": certificates}), encoding="utf-8")
        os.chmod(staged, 0o644)
        staged.replace(policy)
    return len(certificates)


if __name__ == "__main__":
    count = write_policies()
    if count:
        print(f"[stage2] Chromium trusts {count} locally added CA certificate(s)")
    sys.exit(0)
