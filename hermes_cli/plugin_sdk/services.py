"""Compose one plugin's `Services` from the host facades on its context."""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from .adapters import _ensure_active, _Mcp, _Media, _OAuth, _Tools
from .backends import PluginBackends, _Backends
from .cron import _Cron
from .facts import _Models
from .http import _Http
from .llm import _Llm
from .model_host import ModelHost, ModelSecrets, ProfileModelHost, model_manifest, process_env
from .policy import HostPolicy, _Events, _HostSettings, _Policy, _Redaction, _Secrets, _Settings, _skills, _StateAdapter
from .sessions import _Sessions
from .skills import _skill_discovery, _resolve_skill

if TYPE_CHECKING:
    from hermes_sdk import Services
    from hermes_sdk.services import CuratedMemory, SkillInfo
    from .activation import Registrar

__all__ = [
    "HostPolicy",
    "ModelHost",
    "ModelSecrets",
    "ProfileModelHost",
    "bind_services",
    "model_manifest",
    "process_env",
]


def bind_services(
    ctx: "Registrar", *, is_disposed: Callable[[], bool] | None = None
) -> "Services":
    from hermes_sdk import Services
    from hermes_sdk.services import Profiles

    check = _ensure_active(is_disposed)

    def media() -> _Media:
        check()
        return _Media(ctx, check)

    def data_dir() -> Path:
        check()
        return Path(ctx.policy.data_dir())

    def legacy_data_dir() -> Path:
        check()
        return Path(ctx.policy.legacy_data_dir())

    def shared_data_dir() -> Path:
        check()
        return Path(ctx.policy.shared_data_dir())

    def curated_memory(target: "CuratedMemory") -> str:
        check()
        return ctx.policy.curated_memory(target)

    def profile_home() -> Path:
        check()
        return Path(ctx.policy.profile_home())

    def media_dir(kind: str) -> Path:
        check()
        return Path(ctx.policy.media_dir(kind))

    def has_provider(family: str, name: str) -> bool:
        check()
        return bool(ctx.has_provider(family, name))

    def inventory():
        check()
        return ctx.inventory()

    def profiles() -> Profiles:
        check()
        names, active = ctx.sdk_profiles()
        return Profiles(tuple(names), active)

    def cli_prefix() -> str:
        check()
        return str(ctx.sessions.cli_prefix())

    def process_role():
        check()
        return ctx.process_role()

    def skills() -> "tuple[SkillInfo, ...]":
        check()
        return _skills(ctx)

    return Services(
        _Settings(ctx, check), _Secrets(ctx, check), _Llm(ctx, check),
        _Redaction(ctx, check), _Policy(ctx, check),
        _OAuth(ctx, check), _Sessions(ctx, check), _Backends(PluginBackends(ctx), check),
        _Http(ctx, check), _Models(ctx, check),
        media, data_dir, profile_home,
        media_dir, has_provider, inventory,
        tools=_Tools(ctx, check), cron=_Cron(ctx, check), _profiles=profiles,
        _process_role=process_role,
        mcp=_Mcp(ctx, check), host_settings=_HostSettings(ctx, check), _skills=skills,
        state=_StateAdapter(ctx, check), events=_Events(ctx, check),
        _legacy_directory=legacy_data_dir, _curated_memory=curated_memory,
        _cli_prefix=cli_prefix, _shared_directory=shared_data_dir,
        _skill_discovery=lambda: _skill_discovery(ctx, check),
        _resolve_skill=lambda selector: _resolve_skill(ctx, check, selector),
    )
