"""Who may see account detail (plan, spend, resets, rate limits) under ``privacy.private_account_usage``.

The one decision ``/status``, ``/usage``, ``/billing`` and ``/topup`` share: the setting of the
profile that owns the chat, read so that a broken config fails closed, and whether the chat is a
one-to-one chat with the bot's owner.
"""

from __future__ import annotations

import enum
import logging

from gateway.slash_access import is_private_chat, policy_for_runner_source

logger = logging.getLogger("gateway.run")


class AccountView(enum.Enum):
    """How much account detail a reply may carry under ``privacy.private_account_usage``."""

    OPEN = "open"            # setting off: everything, as before
    OWNER = "owner"          # setting on, owner's private chat: everything, missing data said so
    WITHHELD = "withheld"    # setting on, anywhere else: session stats only plus a DM invite


def account_view(runner, source) -> AccountView:
    """How much account detail a reply from *runner* to *source* may carry."""
    if not private_account_usage_on(runner, source):
        return AccountView.OPEN
    return AccountView.OWNER if is_private_owner_chat(runner, source) else AccountView.WITHHELD


def private_account_usage_on(runner, source) -> bool:
    """``privacy.private_account_usage`` of the profile that owns *source*. An absent file, section
    or key is off; a config that cannot be read (user file, managed overlay or config backend), a
    ``privacy`` section that is present but not a mapping (``null`` included) or a present
    non-boolean value (``null`` included) fails closed (on), so a broken config never exposes
    account detail in a shared chat."""
    from gateway.run import _gateway_config_home
    from hermes_cli import managed_scope
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.config_effective import load_user_config_effective

    try:
        with runner._profile_scope_for_source(source):
            # The effective loader drops a malformed managed overlay silently; an administrator's
            # pinned setting must not vanish with it, so the managed file is read strictly first.
            managed_scope.load_managed_config(strict=True)
            config = load_user_config_effective(_gateway_config_home() / "config.yaml",
                                                fail_closed=True, backup=False)
        if "privacy" not in config:
            return False
        privacy = config["privacy"]
        if not isinstance(privacy, dict):
            logger.warning("privacy section is not a mapping (%s); withholding account usage",
                           type(privacy).__name__)
            return True
        if "private_account_usage" not in privacy:
            return False
        value = privacy["private_account_usage"]
    # ConfigBackendUnavailable is a SystemExit, which ``except Exception`` would let escape.
    except (ConfigBackendUnavailable, Exception):  # health: allow BLE001 -- any unreadable config withholds
        logger.warning("privacy.private_account_usage unreadable; withholding account usage", exc_info=True)
        return True
    if isinstance(value, bool):
        return value
    logger.warning("privacy.private_account_usage is not a boolean (%r); withholding account usage", value)
    return True


def is_private_owner_chat(runner, source) -> bool:
    """A one-to-one chat with the bot's owner: admin when slash gating is on, any allowed user otherwise."""
    return is_private_chat(source) and policy_for_runner_source(runner, source).is_admin(
        getattr(source, "user_id", None))
