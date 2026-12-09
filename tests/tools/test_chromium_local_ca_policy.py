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


def test_a_malformed_pem_body_is_skipped_and_certificates_keep_path_order(tmp_path):
    ca_dir = tmp_path / "ca-certificates"
    ca_dir.mkdir()
    (ca_dir / "broken.crt").write_text(
        "-----BEGIN CERTIFICATE-----\nQUJD!!!!\n-----END CERTIFICATE-----\n", encoding="ascii")
    # Written out of order: the policy lists them by path, so a reboot never reorders the file.
    for index in (7, 2, 9, 0, 5, 1, 8, 3, 6, 4):
        (ca_dir / f"ca-{index}.crt").write_text(_pem(f"root-{index}".encode()), encoding="ascii")
    policy_dir = tmp_path / "policies"

    assert policy.write_policies(ca_dir, (policy_dir,)) == 10
    written = json.loads((policy_dir / policy.POLICY_NAME).read_text(encoding="utf-8"))
    assert written["CACertificates"] == [base64.b64encode(f"root-{i}".encode()).decode() for i in range(10)]


def test_policy_folders_are_readable_by_the_browser_whatever_the_umask(tmp_path):
    """Chromium runs as the gateway's user: folders created under a tight umask still read 0755."""
    import os

    ca_dir = tmp_path / "ca-certificates"
    ca_dir.mkdir()
    (ca_dir / "proxy.crt").write_text(_pem(b"proxy-root"), encoding="ascii")
    policy_dir = tmp_path / "etc" / "chromium" / "policies" / "managed"
    previous = os.umask(0o077)
    try:
        policy.write_policies(ca_dir, (policy_dir,))
    finally:
        os.umask(previous)
    for folder in (tmp_path / "etc", tmp_path / "etc" / "chromium", policy_dir.parent, policy_dir):
        assert folder.stat().st_mode & 0o777 == 0o755, folder
    assert (policy_dir / policy.POLICY_NAME).stat().st_mode & 0o777 == 0o644


def test_a_start_that_cannot_write_the_policy_prints_one_line_not_a_traceback(monkeypatch, capsys):
    def refused(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied", "/etc/chromium")

    monkeypatch.setattr(policy, "write_policies", refused)
    assert policy.main() == 0
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "Chromium CA policy not written" in err and "Traceback" not in err


def test_every_boot_runs_the_policy_step_as_root():
    """The stage2 hook (root, every boot) runs the script with the image's Python, isolated, and not
    through ``as_hermes``: only root can write the policy under /etc."""
    hook = (SCRIPT.parent / "stage2-hook.sh").read_text(encoding="utf-8").splitlines()
    step = '"$INSTALL_DIR/.venv/bin/python" -I "$INSTALL_DIR/docker/chromium_local_ca_policy.py"'
    lines = [line for line in hook if step in line]
    assert len(lines) == 1 and lines[0].startswith(step)
