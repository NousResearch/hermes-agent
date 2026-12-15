"""Sensitive-page shield contract: a protected page's view never leaves the browser tool, input is not sent
to one, and a handback makes only the approved page readable."""

from __future__ import annotations

import subprocess
import time

import pytest

from browser import sensitive_pages as sp
from browser.session_lifecycle import cleanup_browser

LOGIN = sp.SensitiveFrame(url="http://shop.test/login", kinds=("sign-in",))
CARD = sp.SensitiveFrame(url="http://pay.test/card", kinds=("payment",))


class _Watch:
    """Stands in for the CDP connection: each ``check`` returns the next scripted verdict."""
    verdicts: list[sp.ShieldVerdict] = []

    def __init__(self, _ws_url: str) -> None:
        pass

    def start(self) -> None:
        pass

    def check(self) -> sp.ShieldVerdict:
        return _Watch.verdicts.pop(0)

    def stop(self) -> None:
        pass


@pytest.fixture
def shield(monkeypatch):
    answers: list[str] = []
    monkeypatch.setattr(sp, "ShieldWatch", _Watch)
    monkeypatch.setattr(sp, "_resolve_ws", lambda url: url)
    monkeypatch.setattr("approval.prompt.request_elicitation_consent", lambda *a, **kw: answers.pop(0))
    sp.forget_task("t")
    yield answers
    sp.forget_task("t")


def _exec(tmp_path, verdicts, stdout="SECRET-ON-PAGE"):
    """One guarded browser_exec dispatch whose run writes a screenshot and a workspace file."""
    _Watch.verdicts = list(verdicts)
    ran = []
    shots, workspace = tmp_path / "shots", tmp_path / "ws"
    shots.mkdir(exist_ok=True)
    workspace.mkdir(exist_ok=True)

    def run():
        ran.append(True)
        (shots / "shot.png").write_bytes(b"png")
        (workspace / "page.txt").write_text(stdout)
        return {"proc": subprocess.CompletedProcess([], 0, f"{stdout}\n{shots / 'shot.png'}\n", "")}

    result = sp.guard_exec({"BU_CDP_URL": "ws://127.0.0.1:1"}, "t", time.time(), run,
                           discard_roots=[str(workspace)], image_roots=[str(shots)])
    return result, ran, shots, workspace


def test_withheld_view_leaves_nothing_and_handback_unlocks_only_that_page(tmp_path, shield):
    # A sign-in page appears during the call; the user declines the handback: nothing of it survives.
    shield.append("decline")
    result, ran, shots, workspace = _exec(tmp_path, [sp.ShieldVerdict(), sp.ShieldVerdict(sensitive=[LOGIN])])
    assert ran and result["code"] == "sensitive_page_withheld"
    assert "SECRET-ON-PAGE" not in str(result)
    assert not (shots / "shot.png").exists() and not (workspace / "page.txt").exists()

    # Next call: the user hands the sign-in page back, so the call runs and its output is returned.
    shield.append("accept")
    result, ran, _, _ = _exec(tmp_path, [sp.ShieldVerdict(sensitive=[LOGIN]), sp.ShieldVerdict(sensitive=[LOGIN])])
    assert ran and "SECRET-ON-PAGE" in result["proc"].stdout

    # Closing the task's browser ends the handback: the same sign-in page is withheld again.
    cleanup_browser("t")
    assert sp._approved("t") == set()
    sp.hand_back("t", [LOGIN])

    # A different protected page (a payment frame) is still withheld: the handback named only the login.
    shield.append("decline")
    result, _, _, _ = _exec(tmp_path, [sp.ShieldVerdict(sensitive=[LOGIN]),
                                       sp.ShieldVerdict(sensitive=[LOGIN, CARD])])
    assert result["code"] == "sensitive_page_withheld" and "pay.test/card" in result["error"]
    assert "SECRET-ON-PAGE" not in str(result)


@pytest.mark.parametrize("before", [sp.ShieldVerdict(sensitive=[CARD]), sp.ShieldVerdict(unverifiable="frame gone")])
def test_unapproved_or_unverifiable_page_is_never_driven(tmp_path, shield, before):
    shield.append("decline")
    result, ran, _, _ = _exec(tmp_path, [before])
    assert not ran, "the call ran against a protected (or unchecked) page"
    assert result["code"] == "sensitive_page_withheld"
