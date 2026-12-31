"""Homebrew bottle detection for :func:`hermes_cli.config.detect_install_method` (#180490).

A hermes bottle pours no ``.install_method`` stamp and writes no ``.managed`` marker, so the
Cellar layout is the only signal Homebrew owns the install (the same detection #101676 asks
about, pending a maintainer decision there). Only hermes's own formulae count: living under
another formula's tree does not make Hermes brew-managed — notably a venv interpreter symlinks
into ``Cellar/python@3.14/…``, which must not classify a git or pip install as homebrew. A
receipt (``INSTALL_RECEIPT.json``) or the formula's ``libexec`` directory additionally rejects
lookalike directory names.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from hermes_constants import get_managed_system

_NIX_MANAGED_SYSTEMS = {"nixos", "home-manager"}
_HOMEBREW_FORMULAE = ("hermes", "hermes-agent")


def homebrew_cellar_prefix(path: Path) -> Optional[Path]:
    """Return the Homebrew formula prefix ``…/Cellar/<formula>/<version>`` that contains *path*,
    or None when *path* does not sit inside a hermes formula's installed tree."""
    try:
        resolved = path.resolve()
    except OSError:
        return None
    parts = resolved.parts
    for index, part in enumerate(parts):
        if part != "Cellar" or index + 2 >= len(parts):
            continue
        formula, version = parts[index + 1], parts[index + 2]
        if not formula or not version:
            continue
        if formula not in _HOMEBREW_FORMULAE and not formula.startswith("hermes-agent@"):
            continue
        prefix = Path(*parts[: index + 3])
        if (prefix / "INSTALL_RECEIPT.json").is_file() or (prefix / "libexec").is_dir():
            return prefix
    return None


# Nix installs arrive by several routes (nix run, nix profile, system flake, home-manager) and
# the running process cannot tell which, so the text names the routes instead of one command.
_NIX_UPDATE_MSG = (
    "Update Hermes through the Nix source that installed it "
    "(e.g. nix profile upgrade, or update your flake input and rebuild with nixos-rebuild or home-manager switch)"
)


def get_managed_update_command() -> Optional[str]:
    """Return the preferred upgrade command for a managed install."""
    return _NIX_UPDATE_MSG if get_managed_system() in _NIX_MANAGED_SYSTEMS else None


def is_nix_install_method(method: str) -> bool:
    """True for every install method Nix owns ("nix", "nixos", "home-manager")."""
    return method == "nix" or method in _NIX_MANAGED_SYSTEMS


_UPDATE_COMMAND_BY_METHOD = {
    "docker": "docker pull nousresearch/hermes-agent:latest",
    "apt": "pkg upgrade hermes-agent",  # "apt" == Termux APT by contract; uses Termux's `pkg`.
    "homebrew": "brew upgrade hermes-agent",
}


def recommended_update_command_for_method(method: str) -> str:
    """Return the update command or guidance for a given install method."""
    if is_nix_install_method(method):
        return _NIX_UPDATE_MSG
    return _UPDATE_COMMAND_BY_METHOD.get(method, "hermes update")


def recommended_update_command() -> str:
    """Return the best update command for the current installation.
    Managed state wins over the code-scoped stamp: a managed install can carry a stale stamp
    naming an update path the managed guard refuses."""
    from hermes_cli.config import detect_install_method, get_project_root

    return get_managed_update_command() or recommended_update_command_for_method(
        detect_install_method(get_project_root()))


# Shared by ``cmd_update`` and ``_cmd_update_check`` (hermes_cli/main.py) so the wording never
# forks. The published image excludes ``.git``, so the git update path can never succeed there
# and the generic "reinstall via install.sh" fallback would install a NEW host-side Hermes.
_DOCKER_UPDATE_MESSAGE = """\
✗ ``hermes update`` doesn't apply inside the Docker container.

Hermes Agent runs as a published image (nousresearch/hermes-agent), not a
git checkout — the container has no working tree to pull into.  Update by
pulling a fresh image and restarting your container instead:

  docker pull nousresearch/hermes-agent:latest
  # then restart whatever started the container, e.g.:
  docker compose up -d --force-recreate hermes-agent
  # or, for ad-hoc runs, exit the current container and `docker run` again

Verify the new version after restart:
  docker run --rm nousresearch/hermes-agent:latest --version

Notes:
  • If you pinned a specific tag (e.g. ``:v0.14.0``) the ``:latest`` tag
    won't move your container — pull the newer tag you actually want, or
    switch to ``:latest`` / ``:main`` for rolling updates.  See available
    tags at https://hub.docker.com/r/nousresearch/hermes-agent/tags
  • On a ``-desktop`` tag (the one carrying Bot Screen)?  Keep the suffix:
    the unsuffixed image has no Xvnc/Xfce and no sudo to add them, so
    pulling it stops the bots' screens from starting.
  • Your config and session history live under ``$HERMES_HOME`` (``/opt/data``
    in the container, typically bind-mounted from the host) and persist
    across image upgrades — re-pulling doesn't lose any state.
  • Running a fork?  Build your own image with this repo's ``Dockerfile``
    and replace the ``docker pull`` step with your build/push pipeline."""


def format_docker_update_message() -> str:
    """Return the user-facing message for ``hermes update`` inside Docker."""
    return _DOCKER_UPDATE_MESSAGE
