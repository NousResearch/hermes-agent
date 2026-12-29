"""``gh auth status`` exits 1 when any stored account is stale, even one gh is not using."""

import os
import sys

import pytest

from hermes_cli import doctor_state, web_git
from hermes_cli.web_routers import git as git_router

# A gh whose spare account expired: `auth status` fails; the active login answers only when it works.
_FAKE_GH = """#!/bin/sh
case "$1 $2" in
  "api user"|"repo view") exit {active_rc} ;;
  *) exit 1 ;;
esac
"""


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in gh is a shell script")
@pytest.mark.parametrize("active_rc, signed_in", [(0, True), (1, False)])
def test_stale_spare_account_does_not_read_as_signed_out(tmp_path, monkeypatch, active_rc, signed_in):
    gh = tmp_path / "gh"
    gh.write_text(_FAKE_GH.format(active_rc=active_rc), encoding="utf-8")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")

    assert doctor_state._gh_authenticated() is signed_in
    assert git_router._probe_gh_auth() == {"available": True, "authenticated": signed_in}
    assert web_git.review_ship_info(str(tmp_path)) == {"ghReady": signed_in, "pr": None}
