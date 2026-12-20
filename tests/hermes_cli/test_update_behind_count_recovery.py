"""Behind-count recovery via the GitHub compare API (source_check.py).

The class of bug: any code path that knows two tip SHAs but has no local
history to count across (shallow installer clones, ls-remote-only probes)
used to fabricate a count of ``1`` — the UI then rendered "+1" / "1 commit
behind" forever while the real distance grew (#84591: 61 commits behind,
indicator said 1). The fix has two halves:

1. Honesty: never fabricate a number. Uncountable = UPDATE_AVAILABLE_NO_COUNT
   sentinel (CLI) / null (desktop), rendered as a generic "update available".
2. Accuracy: recover the exact count via GitHub's compare API, which knows
   the full graph regardless of local clone depth; a fork-only HEAD (a SHA
   upstream has never seen) counts from its merge base with the tracked
   branch, which does exist upstream.
"""

import json
import urllib.error
from email.message import Message
from pathlib import Path
from unittest.mock import patch

import pytest

from hermes_cli import source_check

SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40  # merge-base with origin/main: exists upstream, unlike a fork-only HEAD


class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self, limit=None):
        return self._payload if limit is None else self._payload[:limit]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _patch_urlopen(payload):
    return patch(
        "urllib.request.urlopen",
        return_value=_FakeResponse(json.dumps(payload).encode()),
    )


# ---------------------------------------------------------------------------
# _github_compare_behind
# ---------------------------------------------------------------------------


def test_compare_behind_returns_ahead_by():
    with _patch_urlopen({"ahead_by": 61, "status": "ahead"}):
        assert source_check._github_compare_behind(SHA_A, SHA_B) == 61


def test_compare_behind_zero_means_local_ahead():
    with _patch_urlopen({"ahead_by": 0, "status": "behind"}):
        assert source_check._github_compare_behind(SHA_A, SHA_B) == 0


def test_compare_behind_rejects_short_shas_without_network():
    with patch("urllib.request.urlopen") as mock_open:
        assert source_check._github_compare_behind("abc123", SHA_B) is None
        assert source_check._github_compare_behind(SHA_A, "") is None
        assert source_check._github_compare_behind(None, SHA_B) is None
    mock_open.assert_not_called()


def test_compare_behind_network_failure_returns_none():
    with patch("urllib.request.urlopen", side_effect=OSError("offline")):
        assert source_check._github_compare_behind(SHA_A, SHA_B) is None


def test_compare_behind_reads_payloads_beyond_the_default_limit(monkeypatch):
    raw = json.dumps({"ahead_by": 7, "filler": "x" * (3 * 1024 * 1024)}).encode()
    assert len(raw) > source_check._READ_LIMIT_BYTES
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: _FakeResponse(raw))
    assert source_check._github_compare_behind(SHA_A, SHA_B) == 7


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "diverged"},  # no ahead_by
        {"ahead_by": -3},  # negative
        {"ahead_by": "12"},  # wrong type
        {"ahead_by": True},  # bool masquerading as int
        [],  # wrong shape
    ],
)
def test_compare_behind_rejects_malformed_payloads(payload):
    with _patch_urlopen(payload):
        assert source_check._github_compare_behind(SHA_A, SHA_B) is None


# ---------------------------------------------------------------------------
# _behind_count — fork-only HEAD recovery


def _fork_checkout(head: str) -> source_check._Checkout:
    return source_check._Checkout(
        root=Path("/nonexistent/hermes-agent"),
        git="git",
        embedded=None,
        head=head,
        current_branch="integration/all",
        origin="git@github.com:NousResearch/hermes-agent.git",
        repository="NousResearch/hermes-agent",
        dirty=True,
    )


def test_behind_count_recovers_fork_only_head_from_merge_base(monkeypatch):
    co = _fork_checkout("f" * 40)

    def fake_urlopen(req, timeout=None):
        url = req.full_url
        if f"compare/{co.head}..." in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)
        assert f"compare/{SHA_C}...{SHA_B}" in url
        return _FakeResponse(json.dumps({"ahead_by": 61}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(source_check, "_git_stdout",
                        lambda args, **kwargs: SHA_C if args[0] == "merge-base" else None)

    behind, _ = source_check._behind_count(co, SHA_B, "integration/all")
    assert behind == 61


def test_behind_count_direct_compare_wins_without_merge_base_recovery(monkeypatch):
    co = _fork_checkout(SHA_A)
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url)
        return _FakeResponse(json.dumps({"ahead_by": 12}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(source_check, "_git_stdout", lambda args, **kwargs: SHA_C)

    behind, _ = source_check._behind_count(co, SHA_B, "main")
    assert behind == 12
    assert len(calls) == 1


def test_behind_count_fork_only_head_without_shared_base_stays_uncounted(monkeypatch):
    co = _fork_checkout("f" * 40)

    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr("urllib.request.urlopen", offline)
    monkeypatch.setattr(source_check, "_git_stdout", lambda args, **kwargs: None)

    behind, _ = source_check._behind_count(co, SHA_B, "integration/all")
    assert behind == source_check.UPDATE_AVAILABLE_NO_COUNT


# ---------------------------------------------------------------------------
# Forward-only channel pins on a carried branch
# ---------------------------------------------------------------------------


def _stable_pin(head: str):
    from hermes_cli.source_releases import SourceTarget

    return SourceTarget(
        requested_channel="stable", channel="stable", repository="NousResearch/hermes-agent",
        commit=head, branch=None, version="0.22.5", build_id=None, ahead=True, ahead_proven=True,
    )


def test_forward_only_pin_on_a_carried_branch_never_probes_main(monkeypatch):
    co = _fork_checkout(SHA_B)
    monkeypatch.setattr(source_check, "resolve_source_target", lambda *args, **kwargs: _stable_pin(SHA_B))
    monkeypatch.setattr(source_check, "_branch_tip", lambda *args, **kwargs: pytest.fail("release must not probe main"))

    result: dict = {}
    source_check._resolve_channel(result, "stable", co, forward_only=True)

    assert result["behind"] == 0
    assert result["targetSha"] == SHA_B
    assert result["aheadOfRelease"] is True
    assert "upstreamSha" not in result


def test_forward_only_pin_on_main_keeps_the_quiet_zero(monkeypatch):
    co = source_check._Checkout(
        root=Path("/nonexistent/hermes-agent"), git="git", embedded=None, head=SHA_B,
        current_branch="main", origin="git@github.com:NousResearch/hermes-agent.git",
        repository="NousResearch/hermes-agent", dirty=False,
    )
    monkeypatch.setattr(source_check, "resolve_source_target", lambda *args, **kwargs: _stable_pin(SHA_B))
    monkeypatch.setattr(source_check, "_branch_tip", lambda *args, **kwargs: pytest.fail("main must not probe"))

    result: dict = {}
    source_check._resolve_channel(result, "stable", co, forward_only=True)

    assert result["behind"] == 0


def test_forward_only_pin_at_main_tip_stays_zero(monkeypatch):
    co = _fork_checkout(SHA_B)
    monkeypatch.setattr(source_check, "resolve_source_target", lambda *args, **kwargs: _stable_pin(SHA_B))
    monkeypatch.setattr(source_check, "_branch_tip", lambda *args, **kwargs: (SHA_B, False, None))
    monkeypatch.setattr(source_check, "_behind_count", lambda *args, **kwargs: pytest.fail("nothing to count"))

    result: dict = {}
    source_check._resolve_channel(result, "stable", co, forward_only=True)

    assert result["behind"] == 0


def test_record_upstream_target_exposes_the_checked_target(monkeypatch):
    co = _fork_checkout(SHA_B)
    monkeypatch.setattr(
        source_check,
        "_git_stdout",
        lambda args, **kwargs: "2026-12-04T04:14:00-05:00" if "show" in args else None,
    )

    result: dict = {"targetSha": SHA_B, "commits": []}
    source_check._record_upstream_target(result, co)

    assert result["upstreamSha"] == SHA_B
    assert result["upstreamDate"] == "2026-12-04T04:14:00-05:00"


def test_record_upstream_target_uses_compare_commit_date_when_unfetched(monkeypatch):
    co = _fork_checkout(SHA_A)
    monkeypatch.setattr(source_check, "_git_stdout", lambda args, **kwargs: None)

    result: dict = {"targetSha": SHA_B, "commits": [{"sha": SHA_B, "at": 1796357640000}]}
    source_check._record_upstream_target(result, co)

    assert result["upstreamSha"] == SHA_B
    assert result["upstreamDate"] == "2026-12-04T04:14:00+00:00"
