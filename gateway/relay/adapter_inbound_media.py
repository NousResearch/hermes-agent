"""Localize Relay attachments while preserving their parallel metadata."""
import asyncio
import logging
from typing import Optional

from gateway.platforms.base_media_flags import pad_inline_flags
from gateway.profile_routing import ProfileRouteRejected
from hermes_cli.config_backend import ConfigBackendUnavailable

logger = logging.getLogger(__name__)


def _is_web_url(url: str) -> bool:
    """The wire names attachments by URL. Anything else (a bare path, ``file:``) must not stay in
    ``media_urls``, where every later step reads an absolute path as a file already saved here."""
    return url.lower().startswith(("http://", "https://"))


async def localize_for_route(adapter, event) -> None:
    """``localize_inbound_media`` under the config of the profile *event* is routed to: the relay
    reader runs it before admission binds that profile, and whether a private address may be
    fetched is that profile's setting. A profile this gateway does not serve fetches nothing; one
    that cannot be read now is treated as not allowing private addresses, since admission may bind
    it a moment later and the message must not have lost its attachments by then."""
    if not getattr(event, "media_urls", None):
        return
    # Before the scope: the relay URL and credentials are the receiving adapter's, not the route's.
    client = adapter._get_media_client()
    enter = getattr(getattr(adapter, "gateway_runner", None), "_async_profile_scope_for_source", None)
    if getattr(event, "source", None) is None or not callable(enter):
        await localize_inbound_media(event, lambda: client)
        return
    bound = False
    try:
        async with enter(event.source):  # pins no identity on the source: admission does that
            bound = True
            await localize_inbound_media(event, lambda: client)
    except ProfileRouteRejected:  # logged where it was raised; admission refuses the event
        _keep_media(event, [])
    except (Exception, ConfigBackendUnavailable) as exc:  # health: allow BLE001 -- an unreadable profile costs its opt-out, never the message
        logger.warning("relay attachments: the routed profile's scope failed: %s", exc)
        if not bound:  # else the attachments are already localized
            await localize_inbound_media(event, lambda: client, public_only=True)


async def _may_stay_a_url(url: str, limits: dict[str, bool]) -> bool:
    """With no client nothing is fetched, so the address check runs here."""
    from utils.url_safety import UrlVerdict, check_url  # here: a gateway updated in place holds the old module
    if not _is_web_url(url):
        return False
    try:
        verdict = await asyncio.to_thread(check_url, url, **limits)
    except ConfigBackendUnavailable:  # a SystemExit; an opt-out that cannot be read is off
        verdict = await asyncio.to_thread(check_url, url, public_only=True)
    return verdict is not UrlVerdict.BLOCKED


def _keep_media(event, kept: list[tuple[str, str, str, Optional[bool]]]) -> None:
    """Make *kept* the event's attachments and say in the text how many were dropped."""
    missing = len(event.media_urls) - len(kept)
    legacy_unflagged = not getattr(event, "media_text_inlined", None)
    event.media_urls, event.media_types, event.media_filenames, event.media_text_inlined = (
        [entry[i] for entry in kept] for i in range(4))
    if legacy_unflagged:
        # [] and [None, ...] mean the same, but the admission payload stores the list verbatim:
        # keep [] so a retry of a delivery committed before per-file flags still matches.
        event.media_text_inlined = []
    if missing:
        # Same wording as native admission; no untrusted URL/name/MIME/error text.
        note = "[The user sent an attachment (file) that could not be retrieved.]"
        event.text = "\n".join(filter(None, [event.text, *([note] * missing)]))


async def localize_inbound_media(event, get_media_client, *, public_only: bool = False) -> None:
    """Download connector re-hosted attachments to local temp paths — every NATIVE
    adapter presents inbound media as LOCAL FILE PATHS (vision/file tools consume
    paths). Best-effort per entry: a failed download drops that entry (leaving a
    content-free note in the text), never the message. A public URL that merely failed
    stays as a URL; one on a non-public address is dropped. With no client nothing is fetched and
    re-host URLs are dropped (they'd 401 downstream). ``public_only`` ignores
    ``security.allow_private_urls``."""
    # Passed on only when set: a gateway updated in place holds the old client, without the parameter.
    limits = {"public_only": True} if public_only else {}
    try:
        urls = list(getattr(event, "media_urls", None) or [])
        if not urls:
            return
        # Filter all per-attachment fields together so survivors keep their own semantics.
        types = list(getattr(event, "media_types", None) or []) + [""] * len(urls)
        names = list(getattr(event, "media_filenames", None) or []) + [""] * len(urls)
        flags = pad_inline_flags(event)
        client = get_media_client()
        localized: list[tuple[str, str, str, Optional[bool]]] = []
        for url, mime, name, inlined in zip(urls, types, names, flags):
            if not isinstance(url, str) or not url:
                continue
            try:
                if client is None:
                    # No connector origin to classify against: drop anything that could be
                    # a re-host (it would 401 downstream) rather than guess.
                    if "/relay/media/" not in url and await _may_stay_a_url(url, limits):
                        localized.append((url, mime, name, inlined))
                    continue
                # The path is a random temp name; the original name rides beside it.
                got = await client.download_with_name(url, suggested_name=name or None, **limits)
            except ValueError:  # MediaAddressRefused: the turn must not be pointed at it either
                continue
            except Exception as exc:  # health: allow BLE001 -- costs this entry only: the rest must still be filtered
                logger.warning("relay attachment dropped, its download raised %s", type(exc).__name__)
                continue
            if got:
                localized.append((got[0], mime, got[1], inlined))
            elif not client.is_relay_media_url(url) and _is_web_url(url):
                # A public URL still has value as a URL; a dead re-host does not.
                localized.append((url, mime, name, inlined))
        _keep_media(event, localized)
    except Exception:
        logger.debug("relay inbound media localization failed", exc_info=True)
