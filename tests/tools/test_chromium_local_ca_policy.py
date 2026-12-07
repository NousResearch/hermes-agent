"""The boot step that makes Chromium trust the host's locally added CAs (docker/chromium_local_ca_policy.py)."""

from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "docker" / "chromium_local_ca_policy.py"
_spec = importlib.util.spec_from_file_location("chromium_local_ca_policy", SCRIPT)
assert _spec and _spec.loader
policy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(policy)


def _pem(der: bytes) -> str:
    body = base64.b64encode(der).decode()
    lines = "\n".join(body[i:i + 64] for i in range(0, len(body), 64))
    return f"-----BEGIN CERTIFICATE-----\n{lines}\n-----END CERTIFICATE-----\n"


def test_every_local_ca_becomes_a_chromium_trust_anchor_and_leaves_when_removed(tmp_path):
    """An egress proxy's root under the local CA folder reaches both browsers' policy as base64 DER;
    once the host stops adding it, the next boot takes the policy away again."""
    ca_dir = tmp_path / "ca-certificates"
    (ca_dir / "nested").mkdir(parents=True)
    (ca_dir / "adc-proxy-ca.crt").write_text(_pem(b"proxy-root"), encoding="ascii")
    (ca_dir / "nested" / "bundle.crt").write_text(_pem(b"second") + _pem(b"proxy-root"), encoding="ascii")
    (ca_dir / "README").write_text(_pem(b"not-a-crt-file"), encoding="ascii")
    policy_dirs = (tmp_path / "cft", tmp_path / "chromium")

    assert policy.write_policies(ca_dir, policy_dirs) == 2
    expected = [base64.b64encode(b"proxy-root").decode(), base64.b64encode(b"second").decode()]
    for policy_dir in policy_dirs:
        written = json.loads((policy_dir / policy.POLICY_NAME).read_text(encoding="utf-8"))
        assert written == {"CACertificates": expected}

    for crt in ca_dir.rglob("*.crt"):
        crt.unlink()
    assert policy.write_policies(ca_dir, policy_dirs) == 0
    assert not any((policy_dir / policy.POLICY_NAME).exists() for policy_dir in policy_dirs)
