"""Where a generated service definition points when the CLI runs from a managed environment copy.

``hermes gateway install`` (and the launchd/systemd unit refreshes) embed the checkout the command
ran from as the service's project root. Under the PM-managed install layout that checkout is
``<home>/installs/<pkg>/environments/<generation>/workspace``, a generation the next update replaces;
the unit then names a directory that no longer exists (#130116). The stable tree is the install's own
``hermes-agent`` checkout, so a service definition resolves to that whenever the caller sits inside a
managed environment workspace, and refuses to write a unit when that checkout has no launcher.
"""

from __future__ import annotations

from pathlib import Path

from hermes_constants import get_hermes_home, named_profile_home


def _service_project_root(root: Path) -> Path:
    """Use the stable install tree when invoked from a managed environment copy."""
    root = root.resolve()
    try:
        install_home = Path(get_hermes_home()).resolve()
        profile_home = named_profile_home(install_home)
        install_root = profile_home.parent.parent if profile_home is not None else install_home
        relative = root.relative_to(install_root / "installs")
        parts = relative.parts
        if len(parts) >= 4 and parts[1] == "environments" and parts[3] == "workspace":
            canonical = install_root / "hermes-agent"
            if not (canonical / ".hermes" / "bin" / "hermes").is_file():
                raise RuntimeError(
                    f"Refusing service definition: canonical launcher is missing at {canonical}. "
                    "Re-run the service command from a normal Hermes installation."
                )
            return canonical
    except (OSError, ValueError):
        pass
    return root
