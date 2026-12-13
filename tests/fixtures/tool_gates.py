"""Host-binary gates for tests that drive an external tool in a full-suite lane.

Doctrine (see ``tests/ci/test_e2e_tmux_required.py``): a skip is green over zero coverage. On a
developer box a missing binary may skip, but in a CI run it must fail — every
CI full-suite lane (the GitHub ``test`` job, Woodpecker ``nmm-suite``)
promises to run the tests that call this, and each commits to the binaries
those tests need (the ``test`` job installs pnpm and its image ships tmux;
nmm-suite is the fork's full-suite lane and goes red, not green, when a
binary is gone from its image).
"""

from __future__ import annotations

import os
import shutil

import pytest


def require_tool(binary: str, why: str) -> str:
    """Return the resolved path to *binary*; skip without it, except under CI, where it fails.

    Call it as the first statement of the test (or in its fixture). *why*
    names the lane contract the binary belongs to and appears in the CI
    failure message.
    """
    path = shutil.which(binary)
    if path is not None:
        return path
    if os.environ.get("CI"):
        pytest.fail(f"{binary} missing in a CI run ({why}): install it in the job")
    pytest.skip(f"needs {binary}")
    raise AssertionError("unreachable: pytest.skip always raises")
