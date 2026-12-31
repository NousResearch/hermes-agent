"""The read-only mounts core hands to a plugin terminal backend that sets ``wants_mounts``.

Skill folders go to any such backend. Credential files go only to a bundled plugin or a catalog install at tier
verified or official, read from the install record of the profile the sandbox is created in.
"""

import atexit
import logging
import shutil
import tempfile
import weakref
from pathlib import Path

from agent.terminal_env_provider import SandboxMount, TerminalEnvironmentProvider
from agent.terminal_env_registry import _registry, provider_flag
from hermes_cli.plugins import get_plugin_manager
from hermes_cli.plugins_cmd_catalog import login_backend_provenance_error
from hermes_constants import get_hermes_home
from terminal_backends.credential_files import get_credential_file_mounts, get_skills_directory_mount

logger = logging.getLogger(__name__)

CREDENTIAL_MOUNT_RULE = ("credential files are mounted only into terminal backends from plugins bundled with Hermes or "
                         "installed from the Hermes plugin catalog at tier verified or official")


class SkillCopies:
    """The symlink-free skill copies made for one environment, removed once nothing can be using them."""

    def __init__(self) -> None:
        self._root: Path | None = None

    def new_dir(self) -> Path:
        if self._root is None:
            self._root = Path(tempfile.mkdtemp(prefix="hermes-skills-safe-"))
        return Path(tempfile.mkdtemp(dir=self._root))

    def hand_to(self, env: object | None) -> None:
        """Keep the copies as long as *env*, or remove them now when no environment was created. A shell's
        ``SharedClose`` outlives the shell while a replacement may still use the same container."""
        if self._root is None:
            return
        if env is None:
            shutil.rmtree(self._root, ignore_errors=True)
            return
        from terminal_backends.plugin import PrefixedShell, SandboxedShell  # health: allow PLC0415 -- only copies need it
        closing = env._closing if isinstance(env, (SandboxedShell, PrefixedShell)) else None
        try:
            # Runs at interpreter exit too, for an environment nobody cleaned up.
            weakref.finalize(closing or env, shutil.rmtree, self._root, ignore_errors=True)
        except TypeError:  # a ``__slots__`` environment cannot be watched
            atexit.register(shutil.rmtree, self._root, ignore_errors=True)


def _credential_refusal(provider: TerminalEnvironmentProvider) -> str:
    """Why *provider*'s plugin may not receive credential files, or "" when it may."""
    manager, name = get_plugin_manager(), provider.name.strip().lower()
    manifest = manager.provider_manifest("terminal_environment_provider", name)
    if manifest is None or _registry.snapshot_registration(name, scope=manager.scope_key) is not provider:
        return f"{CREDENTIAL_MOUNT_RULE}; no plugin of this profile owns this backend"
    return login_backend_provenance_error(manifest, rule=CREDENTIAL_MOUNT_RULE)


def _credential_mounts(provider: TerminalEnvironmentProvider) -> list[SandboxMount]:
    mounts = [SandboxMount("credential", m["host_path"], m["container_path"])
              for m in get_credential_file_mounts(home=get_hermes_home())]
    refusal = _credential_refusal(provider) if mounts else ""
    if refusal:
        logger.warning("Terminal backend '%s' gets no credential files: %s", provider.name, refusal)
        return []
    return mounts


def mount_arguments(provider: TerminalEnvironmentProvider, copies: SkillCopies, *,
                    probe_only: bool) -> dict[str, tuple[SandboxMount, ...]]:
    """The ``mounts`` argument for *provider*'s ``create_environment``; empty when it did not opt in, so an
    existing signature is called as before. A prompt-time probe runs no skill and gets no files."""
    if provider_flag(provider.name, "wants_mounts") is not True:
        return {}
    if probe_only:
        return {"mounts": ()}
    try:
        skills = [SandboxMount("skills", m["host_path"], m["container_path"])
                  for m in get_skills_directory_mount(new_copy_dir=copies.new_dir)]
    except OSError:
        logger.warning("Could not prepare the skill folders for terminal backend '%s'", provider.name, exc_info=True)
        skills = []
    return {"mounts": (*skills, *_credential_mounts(provider))}
