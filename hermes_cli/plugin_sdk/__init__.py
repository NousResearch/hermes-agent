"""Host side of `hermes_sdk`: how Hermes loads, serves and checks packages that export a `Plugin`.

- `runtime`: choose a package's native or SDK entry point; discover category providers.
- `activation`: register one activated declaration through the native registrars.
- `model_publish`, `model_host`: publish model-provider profiles; the host facts those packages read.
- `services`: compose one plugin's `Services`.
- `dashboard`: those `Services` for a dashboard route, bound to the requesting profile.
- `adapters`, `backends`, `cron`, `facts`, `http`, `llm`, `policy`, `sessions`: the services it composes.
- `cli`, `delivery`, `model`, `platform`, `surface`, `tasks`: commands, hook delivery, model requests,
  transports and routes, prompts, background work.
- `imports`: what a CLI command of a reviewed plugin may write into other profiles.
- `admission`, `manifest`: catalog checks and generated manifest capabilities.
"""

from .model_publish import publish_profiles
from .runtime import (
    LegacyNotices,
    _declaration as _declaration,
    category_context,
    declared_capabilities,
    declared_computer_use,
    declared_engine,
    inspection,
    legacy_entry,
    memory_registration,
    registration,
)

__all__ = [
    "LegacyNotices",
    "category_context",
    "declared_capabilities",
    "declared_computer_use",
    "declared_engine",
    "inspection",
    "legacy_entry",
    "memory_registration",
    "publish_profiles",
    "registration",
]
