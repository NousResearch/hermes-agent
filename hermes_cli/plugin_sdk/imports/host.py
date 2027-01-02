"""The gate, and the import calls of one CLI command. Plain values cross; no profile path is taken from the plugin."""

import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .skills import install_skill, installed_skills
from .target import Target

if TYPE_CHECKING:
    from hermes_cli.plugins_context import PluginContext

logger = logging.getLogger(__name__)

IMPORT_RULE = ("importing into profiles is available only to plugins bundled with Hermes or installed from the "
               "Hermes plugin catalog at tier verified or official")


@contextmanager
def open_imports(ctx: "PluginContext") -> Iterator[Callable[..., Any] | None]:
    """The import calls of *ctx*'s plugin while one of its CLI commands runs, or None when it may not import."""
    from hermes_cli.plugins_cmd_catalog import login_backend_provenance_error
    from hermes_cli.plugins_loader import _plugin_home_scope

    with _plugin_home_scope(ctx._manager.owner_home):
        refused = login_backend_provenance_error(ctx.manifest, rule=IMPORT_RULE)
    if refused:
        logger.debug("Plugin %s gets no imports: %s", ctx.plugin_id, refused)
        yield None
        return
    calls = HostImports(ctx)
    try:
        yield calls.call
    finally:
        calls.closed = True


class HostImports:
    def __init__(self, ctx: "PluginContext") -> None:
        self._ctx = ctx
        self._targets: list[Target] = []
        self.closed = False

    def call(self, operation: str, *args: Any) -> Any:
        if self.closed:
            raise RuntimeError("Imports are available only while their CLI command runs")
        try:
            if operation in _SERVICE:
                return _SERVICE[operation](self, *args)
            run, target = _TARGET[operation], self._targets[args[0]]
            with target.bound():
                return run(self, target, *args[1:])
        except (FileExistsError, FileNotFoundError):
            raise
        except OSError as exc:  # the plugin host's wire has no OSError, so both loaders raise this
            raise RuntimeError(f"The import could not read or write a file: {exc}") from exc

    # -- profiles -----------------------------------------------------------------------------------
    def _target(self, name: str | None, planned: bool, dry_run: bool) -> dict[str, Any]:
        from hermes_cli import profiles
        from hermes_cli.plugins_loader import _plugin_home_scope

        serving = self._ctx._manager.owner_home
        with _plugin_home_scope(serving):
            if name is None:
                return self._add(Target(profiles.get_active_profile_name(), serving, serving, True, dry_run))
            canon = profiles.normalize_profile_name(name)
            home = Path(profiles.get_profile_dir(canon))
            if profiles.profile_exists(canon):
                return self._add(Target(canon, home, home, True, dry_run))
            profiles.validate_profile_name(canon)
        if not planned:
            raise FileNotFoundError(f"Profile {canon!r} does not exist")
        return self._add(Target(canon, home, serving, False, True))

    def _add(self, target: Target) -> dict[str, Any]:
        from hermes_constants import display_hermes_home

        self._targets.append(target)
        return {"id": len(self._targets) - 1, "name": target.name, "exists": target.exists,
                "display_home": display_hermes_home(target.home), "data_dir": str(self._data_dir(target.home))}

    def _data_dir(self, home: Path) -> Path:
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(home):
            return self._ctx.state.sdk_data_dir

    def _create(self, name: str) -> dict[str, Any]:
        """What ``hermes profile create <name> --clone --no-alias`` does, through the gateway when one runs."""
        from hermes_cli.plugin_sdk.policy import owner_profile_scope
        from hermes_cli.profile_provision import ProfileCreateReceipt, ProfileCreateRequest, provision_profile
        from hermes_cli.profile_provision_gateway import create_through_gateway
        from hermes_cli.profiles import (
            _profile_exists_error, normalize_profile_name, profile_exists, profile_matches_home,
        )

        request = ProfileCreateRequest(name=name, clone_config=True, alias=False)
        with owner_profile_scope(self._ctx._manager.owner_home):
            if profile_exists(name):
                raise _profile_exists_error(normalize_profile_name(name))
            made = create_through_gateway(request, require_local=True) or ProfileCreateReceipt.of(
                request, provision_profile(request))
            for warning in made.warnings:
                logger.warning("Creating profile %s: %s", name, warning)
            if not profile_exists(name) or not profile_matches_home(name, Path(made.path)):
                raise RuntimeError(f"The gateway created profile {name!r} at {made.path} on its own machine, "
                                   "where this command cannot write; run the import there")
        return self._target(name, False, False)

    def _install_skill(self, target: Target, *args: Any) -> dict[str, str]:
        return install_skill(target, self._data_dir(self._ctx._manager.owner_home), *args)


_SERVICE: Mapping[str, Callable[..., Any]] = MappingProxyType(
    {"target": HostImports._target, "create": HostImports._create})
_TARGET: Mapping[str, Callable[..., Any]] = MappingProxyType({
    "working_folder": lambda _calls, target: target.working_folder(),
    "add_memories": lambda _calls, target, *args: target.add_memories(*args),
    "set_persona": lambda _calls, target, *args: target.set_persona(*args),
    "skills": lambda _calls, target: installed_skills(target),
    "install_skill": HostImports._install_skill,
})
