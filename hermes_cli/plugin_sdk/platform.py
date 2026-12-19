"""Bind one SDK transport factory per registered platform."""

from typing import TYPE_CHECKING

from hermes_sdk.platform import Platform, PlatformAdapter
from hermes_sdk.tools import availability_check

if TYPE_CHECKING:
    from hermes_cli.plugin_sdk.activation import Registrar
    from hermes_sdk import Plugin, Services


def bind_platforms(
    ctx: "Registrar", declaration: "Plugin", services: "Services"
) -> None:
    for platform in declaration.platforms:
        bind_platform(ctx, platform, services)


def bind_platform(ctx: "Registrar", platform: Platform, services: "Services") -> None:
    """Each gateway adapter gets its own transport, built beside the plugin, including in a separate host."""

    def create() -> PlatformAdapter:
        return platform.create(services)

    available = availability_check(platform.available)
    ctx.register_sdk_platform(
        platform.name,
        platform.label,
        available=lambda: available(services) is True,
        create=create,
        cards=platform.cards,
    )
