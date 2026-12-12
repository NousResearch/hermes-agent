"""CodeQL detection canaries for the tuned code scanning configuration.

Never imported and never mounted on an app. Each route is a deliberately
unsafe or deliberately safe pattern whose only purpose is to show what the
scanner reports. ``EXPECT ALERT`` routes must be flagged; ``EXPECT CLEAN``
routes must not.
"""
import subprocess
from pathlib import Path

import httpx
from fastapi import APIRouter

from hermes_cli import kanban_db
from hermes_cli.profiles import get_profile_dir
from hermes_constants import get_default_hermes_root
from utils.files import atomic_write_text

router = APIRouter()


# --- path injection: must still be detected -------------------------------------------------

@router.get("/canary/raw-board")
def raw_board(board: str):
    """EXPECT ALERT: board name used as a path component with no validation."""
    return (kanban_db.boards_root() / board / "board.json").read_text()


@router.get("/canary/raw-profile")
def raw_profile(profile: str):
    """EXPECT ALERT: profile name joined into a path with no validation."""
    return (get_default_hermes_root() / "profiles" / profile / "config.yaml").read_text()


@router.post("/canary/direct-write")
def direct_write(path: str, content: str):
    """EXPECT ALERT: a route other than the accepted spot-editor save writes a caller-named path."""
    Path(path).write_text(content, encoding="utf-8")


@router.post("/canary/helper-write")
def helper_write(path: str, content: str):
    """EXPECT ALERT (sink: utils/files.py): the shared write
    helper must stay reported for routes outside the accepted-by-design carve-out."""
    atomic_write_text(path, content)


def _normalize_board_slug(slug: str) -> str:
    """Same name as the real validator in hermes_cli/kanban_db.py; validates nothing."""
    return slug


@router.get("/canary/lookalike-validator")
def lookalike_validator(board: str):
    """EXPECT ALERT: a same-named function elsewhere must not be trusted as the validator."""
    return (kanban_db.boards_root() / _normalize_board_slug(board) / "board.json").read_text()


# --- path injection: the modelled validators must be honoured --------------------------------

@router.get("/canary/validated-board")
def validated_board(board: str):
    """EXPECT CLEAN: the real slug validator returns only regex-checked values."""
    slug = kanban_db._normalize_board_slug(board) or kanban_db.DEFAULT_BOARD
    return (kanban_db.boards_root() / slug / "board.json").read_text()


@router.get("/canary/validated-profile")
def validated_profile(profile: str):
    """EXPECT CLEAN: get_profile_dir rejects anything that is not a valid profile id."""
    return (get_profile_dir(profile) / "config.yaml").read_text()


# --- other rules left on: controls that the default suite still runs --------------------------

@router.get("/canary/command")
def command(arg: str):
    """EXPECT ALERT (py/command-line-injection)."""
    subprocess.run("echo " + arg, shell=True, check=False, timeout=5)


@router.get("/canary/ssrf")
def ssrf(url: str):
    """EXPECT ALERT (py/full-ssrf)."""
    return httpx.get(url).text
