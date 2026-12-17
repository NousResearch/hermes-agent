"""The opt-in browser decision log keeps host + verdict only, per profile, for 30 days."""

import json
import socket
import time
from unittest.mock import patch

import pytest


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _write_config(home, enabled):
    (home / "config.yaml").write_text(f"browser:\n  decision_log: {str(enabled).lower()}\n", encoding="utf-8")


def _evaluate(url, *, private_ok=False):
    from tools.browser_url_policy import evaluate_url_safety
    public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    with patch("browser.session_cloud.is_local_backend", return_value=private_ok), \
         patch("browser.session_cloud.allow_private_urls", return_value=False), \
         patch("socket.getaddrinfo", return_value=public):
        return evaluate_url_safety(url)


def test_records_host_and_verdict_only_when_opted_in(home):
    log = home / "logs" / "browser_decisions.jsonl"
    _evaluate("https://shop.example.com/cart?coupon=PRIVATE-123#pay")
    assert not log.exists()  # off by default

    _write_config(home, True)
    allowed = _evaluate("https://Shop.Example.com:8443/cart?coupon=PRIVATE-123#pay")
    metadata = _evaluate("http://169.254.169.254/latest/meta-data/iam?x=SECRET-Q")

    assert allowed is None and metadata["success"] is False
    raw = log.read_text(encoding="utf-8")
    for leak in ("PRIVATE-123", "SECRET-Q", "cart", "8443", "meta-data", "pay"):
        assert leak not in raw
    entries = [json.loads(line) for line in raw.splitlines()]
    assert [(e["host"], e["decision"], e.get("reason")) for e in entries] == [
        ("shop.example.com", "allow", None),
        ("169.254.169.254", "blocked", "cloud_metadata"),
    ]


def test_prunes_entries_older_than_30_days_on_write_and_clears(home):
    from browser import decision_log
    _write_config(home, True)
    now = time.time()
    decision_log.record("https://old.example/", "allow", now=now - 31 * 86400)
    decision_log.record("https://new.example/", "allow", now=now)

    hosts = [json.loads(line)["host"] for line in decision_log.log_path().read_text().splitlines()]
    assert hosts == ["new.example"]
    assert decision_log.clear() is True
    assert decision_log.read_entries() == []
