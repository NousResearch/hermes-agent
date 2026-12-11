"""Explicit imports for frozen builds. Import each package and add *package.VARIANTS below."""

from hermes_upgrade.passes.api import Variant

VARIANTS: tuple[Variant, ...] = ()
