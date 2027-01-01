"""Config-driven DM / group intake policy shared by the adapters that gate access themselves
(WeCom, WhatsApp; plugin adapters (Weixin, QQ Bot, Yuanbao's ``AccessPolicy``) use it too).

Host contract — the adapter sets these on ``self`` before any predicate runs: ``_dm_policy`` /
``_group_policy`` (``open`` | ``allowlist`` | ``disabled`` | ``pairing``), ``_allow_from`` /
``_group_allow_from`` (iterable of allowlist entries), and ``ALLOW_ALL_ENV_PREFIX`` (class
attribute, e.g. ``"WECOM"``). Platform-specific allowlist matching goes through
``_entry_matches``; env-seeded allowlists that must be re-read live go through
``_live_dm_allow_from``.

Every env read is profile-scoped and fails closed: under multiplexing ``os.environ`` holds the
DEFAULT profile's opt-in, which must never open a secondary bot's DMs (#93522).
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from gateway.platforms._shared import get_scoped_secret

OPTIN_TRUTHY = frozenset({"true", "1", "yes"})
_NOBODY = "no-such-principal"  # an entry that matches this ID is a wildcard: it lists no one by name


def group_sender_entries(groups: Any, chat_id: str) -> list[str]:
    """``groups.<chat_id>.allow_from`` (WeCom): exact key, then case-insensitive, then ``"*"``."""
    if not isinstance(groups, dict):
        return []
    lowered = chat_id.lower()
    rules = (groups.get(chat_id),
             next((v for k, v in groups.items() if isinstance(k, str) and k.lower() == lowered and isinstance(v, dict)), None),
             groups.get("*"))
    rule = next((r for r in rules if isinstance(r, dict)), {})
    entries = rule.get("allow_from") or rule.get("allowFrom")
    if isinstance(entries, str):
        entries = entries.split(",")
    return [e for item in entries if (e := str(item).strip())] if isinstance(entries, (list, tuple, set)) else []


class GroupAccessGrants:
    """The question core asks every adapter about a group message, beside its own allowlists."""

    def group_access_grant(self, source: Any) -> Optional[str]:
        """What the user's settings list by name: ``"sender"`` (this person in this group), ``"chat"``
        (this group) or None. Answer from the live settings; an ``open`` policy, a wildcard or a blocklist
        names no one. The gateway admits ``"sender"``, and ``"chat"`` while no user allowlist is set."""
        return None


class OwnAccessPolicyMixin(GroupAccessGrants):
    ALLOW_ALL_ENV_PREFIX: str = ""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # A host that forgets its prefix would silently read ``_ALLOW_ALL_USERS`` and deny every
        # open-DM deployment whose setup wrote ``<PLATFORM>_ALLOW_ALL_USERS`` — refuse at class creation.
        if not str(cls.ALLOW_ALL_ENV_PREFIX or "").strip():
            raise TypeError(f"{cls.__qualname__} mixes in OwnAccessPolicyMixin but sets no ALLOW_ALL_ENV_PREFIX")

    @property
    def enforces_own_access_policy(self) -> bool:
        return True

    def _allow_all_env_names(self) -> tuple[str, ...]:
        return ("GATEWAY_ALLOW_ALL_USERS", f"{self.ALLOW_ALL_ENV_PREFIX}_ALLOW_ALL_USERS")

    def _open_dm_opted_in(self) -> bool:
        return any(str(get_scoped_secret(name, "") or "").strip().lower() in OPTIN_TRUTHY
                   for name in self._allow_all_env_names())

    def _entry_matches(self, entries: Iterable[str], target: str) -> bool:
        return target in entries

    def _live_dm_allow_from(self) -> Iterable[str]:
        return self._allow_from

    def _is_dm_allowed(self, sender_id: str) -> bool:
        """Strict DM authorization — pairing does not imply access."""
        if self._dm_policy == "allowlist":
            return self._entry_matches(self._live_dm_allow_from(), sender_id)
        return self._dm_policy == "open" and self._open_dm_opted_in()

    def _is_dm_intake_allowed(self, sender_id: str) -> bool:
        """Whether a DM may reach gateway intake; ``pairing`` admits everyone with a principal so the
        handshake can run (the pairing gate itself runs later). A blank principal is never admitted."""
        principal = str(sender_id or "").strip()
        if not principal:
            return False
        return self._dm_policy == "pairing" or self._is_dm_allowed(principal)

    def _is_group_allowed(self, chat_id: str, sender_id: str = "") -> bool:
        """``disabled``/``pairing``/unknown policies never forward group traffic at intake."""
        if self._group_policy == "allowlist":
            return self._entry_matches(self._group_allow_from, chat_id)
        return self._group_policy == "open"

    def group_access_grant(self, source: Any) -> Optional[str]:
        """``GroupAccessGrants.group_access_grant`` from the live group settings above."""
        chat_id, sender_id = str(source.chat_id or ""), str(source.user_id or "")
        if not (chat_id and sender_id and self._is_group_allowed(chat_id, sender_id)):
            return None

        def named(entries: Iterable[str], target: str) -> bool:
            return self._entry_matches([e for e in entries if not self._entry_matches([e], _NOBODY)], target)

        if named(group_sender_entries(getattr(self, "_groups", None), chat_id), sender_id):
            return "sender"
        listed = self._group_policy == "allowlist" and named(self._group_allow_from, chat_id)  # ty: ignore[missing-attribute]  # host contract
        return "chat" if listed else None
