"""Checkout ancestry for the update-restart obligation (``update_cmd_fleet`` sibling).

The obligation records the SHA a pull landed on; the checkout may later sit past it by a carried
local commit (a cherry-picked hotfix). Whether that recorded SHA is still *contained* in HEAD is
the question these readers ask, so the live fleet can be held to the code on disk (#119367).
"""

from __future__ import annotations

import logging
from pathlib import Path
import subprocess

from hermes_cli._subprocess_compat import NO_LAZY_FETCH_ENV, noninteractive_git_env

logger = logging.getLogger(__name__)


def checkout_contains(sha: str) -> bool:
    """True when ``sha`` is an ancestor of (or equal to) the code this checkout runs; False on any
    probe failure.

    Fail-closed on purpose: an unknown ancestry is not evidence that the fleet serves the update.

    A packaged image (Docker, Nix, CI build) carries ``install-stamp.json`` instead of ``.git``;
    with no history to walk, "contained" collapses to "equal to the stamp".
    """
    from hermes_cli.version_info import _stamp_or_none
    from hermes_cli.update_cmd import _m
    stamp = _stamp_or_none()
    if stamp is not None and stamp.commit and (
        stamp.source != "git" or not (Path(_m().PROJECT_ROOT) / ".git").exists()
    ):
        stamped = str(stamp.commit)
        return bool(sha) and (stamped == sha or stamped.startswith(sha) or sha.startswith(stamped))
    try:
        from hermes_cli.update_custody import run_git

        result = run_git(
            ["git"], ["merge-base", "--is-ancestor", sha, "HEAD"],
            cwd=_m().PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
            # A SHA this checkout lacks is not contained; asking the promisor remote for it would
            # download that commit's entire history (on-demand fetches send no "have" lines).
            env={**noninteractive_git_env(), **NO_LAZY_FETCH_ENV},
        )
        return result.returncode == 0
    except Exception as exc:
        logger.debug("Checkout ancestry probe for %s failed: %s", sha[:10], exc)
        return False
