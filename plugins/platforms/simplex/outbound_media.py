"""Which ``MEDIA:`` tags in text handed to SimpleX's ``send()`` are uploaded."""

import contextlib
import functools
import logging
import re
from typing import Optional

from gateway.platforms.base import BasePlatformAdapter, media_tags, remove_media_tags
from hermes_constants import hermes_home_key

logger = logging.getLogger(__name__)


def _policy_scope(adapter: BasePlatformAdapter, source):
    """The delivery scope of *source*'s profile (None: the calling scope). ``_media_delivery_scope``
    falls back to the calling scope when the profile cannot be resolved; here that must raise."""
    resolve = getattr(adapter.gateway_runner, "_media_delivery_scope_for_source", None)
    if source is None or not callable(resolve):
        return contextlib.nullcontext()
    if source.profile_route_rejected:
        raise RuntimeError(f"routed profile {getattr(source, '_rejected_route_profile', None)!r} is not served")
    return resolve(source)


def deliverable_media(adapter: BasePlatformAdapter, chat_id: str, content: str) -> tuple[list[str], str]:
    """``(paths, text without their tags)`` by the shared extractor + delivery filter, never a local
    regex: callers hand send() text whose refused tags (credential paths, code-fenced examples) were
    deliberately left in. A tag that is not uploaded stays in the text. Raises when a profile cannot be
    resolved or its policy cannot be read.

    send() is not told whose text it is, so a tag must name the same allowed file for every profile that
    can be behind it: the chat's routed one, in a group also each member's (``user_id`` routes), and the
    calling scope (a cron job's own profile, delivering to a chat routed elsewhere). Each reads the tag as
    written: a container path means another file under another profile's mounts."""
    users: list[Optional[str]] = [chat_id]  # a direct chat's ID is its sender's
    if chat_id.startswith("group:"):
        routes = getattr(getattr(adapter.gateway_runner, "config", None), "profile_routes", None) or ()
        users = [None, *dict.fromkeys(route.user_id for route in routes if route.user_id)]  # in config order
    sources = [adapter.build_source(chat_id=chat_id, user_id=user_id) for user_id in users]
    tags: dict[tuple[int, int], str] = {}  # span -> path as written
    readings: list[dict[tuple[int, int], Optional[str]]] = []  # per profile: span -> the allowed file it names
    homes = set()
    for source in [*sources, None]:
        with _policy_scope(adapter, source):
            homes.add(hermes_home_key())
            validate = functools.cache(adapter.validate_media_delivery_path)
            found = dict(media_tags(content))
            readings.append({span: validate(path) for span, path in found.items()})
            tags |= found

    @functools.cache  # each fetched copy gets a new name: fetch once per path, not per tag
    def fetch(path: str) -> list[tuple[str, bool]]:
        with _policy_scope(adapter, sources[0]):
            return adapter.filter_media_delivery_paths([(path, False)])

    files: dict[tuple[int, int], str] = {}
    for span in sorted(tags):
        named = {reading.get(span) for reading in readings}
        if len(named) > 1:
            logger.warning("SimpleX: a MEDIA: tag is not the same allowed file for every profile "
                           "behind this chat, leaving it in the text")
        elif path := named.pop():
            files[span] = path
        elif len(homes) == 1 and (fetched := fetch(tags[span])):  # with one profile only it is clear whose sandbox
            files[span] = fetched[0][0]
    if not files:
        return [], content
    text = remove_media_tags(content, list(files)).replace("[[audio_as_voice]]", "").replace("[[as_document]]", "")
    return list(dict.fromkeys(files.values())), re.sub(r"\n{3,}", "\n\n", text).strip()
