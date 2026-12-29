"""Which mentions a Discord message may ping: one policy for the live client and the REST sender."""

from __future__ import annotations

from typing import Any, Optional

from gateway.platforms._shared import extra_or_secret


def allow_mentions_flags(extra: Optional[dict] = None) -> dict[str, bool]:
    """Resolve the four mention permissions — one policy, shared by both send paths.

    Override via ``discord.allow_mentions.*`` in config.yaml (``extra["allow_mentions"]``, per profile)
    or env — a secondary multiplex profile never sees the default profile's env (#72348):

        DISCORD_ALLOW_MENTION_EVERYONE      default false  — @everyone + @here
        DISCORD_ALLOW_MENTION_ROLES         default false  — @role pings
        DISCORD_ALLOW_MENTION_USERS         default true   — @user pings
        DISCORD_ALLOW_MENTION_REPLIED_USER  default true   — reply-ping author
    """
    configured = (extra or {}).get("allow_mentions")
    configured = configured if isinstance(configured, dict) else {}

    def _b(name: str, key: str, default: bool) -> bool:
        # Explicit (scoped) env → this profile's YAML → safe default; a scoped miss never reads
        # another profile's bridged env, and an explicit ``=false`` beats ``everyone: true``.
        raw = extra_or_secret(configured, key, name, None)
        if raw is None:
            return default
        return raw if isinstance(raw, bool) else str(raw).strip().lower() in {"true", "1", "yes", "on"}

    return {
        "everyone": _b("DISCORD_ALLOW_MENTION_EVERYONE", "everyone", False),
        "roles": _b("DISCORD_ALLOW_MENTION_ROLES", "roles", False),
        "users": _b("DISCORD_ALLOW_MENTION_USERS", "users", True),
        "replied_user": _b("DISCORD_ALLOW_MENTION_REPLIED_USER", "replied_user", True),
    }


def allowed_mentions_payload(extra: Optional[dict] = None) -> dict[str, Any]:
    """REST ``allowed_mentions`` body for the out-of-process sender (``_standalone_send``).

    Same policy as the live client (``_build_allowed_mentions``). Without the key Discord parses
    every mention in a REST send, so a cron / ``hermes send`` message carrying ``@everyone`` pings
    the whole server even though the live path would have blocked it.
    """
    flags = allow_mentions_flags(extra)
    return {
        "parse": [name for name in ("everyone", "users", "roles") if flags[name]],
        "replied_user": flags["replied_user"],
    }
