"""Single-file credential stores Hermes writes in a home, for every guard over files handed out: the
file tools (``agent.file_safety``), chat delivery (``gateway.platforms.base``) and the dashboard's file
routes. Whole-directory stores are ``home_data_layout.CREDENTIAL_STORE_DIRS``. Stdlib-only."""
from __future__ import annotations

import re
from contextlib import suppress
from pathlib import Path

from hermes_cli.profiles_export_scrub import GATEWAY_CONNECTION_STORES

# POSIX paths relative to a home. Only Hermes itself writes these, so the file tools neither read nor write them.
TOKEN_STORE_FILES = (
    *GATEWAY_CONNECTION_STORES,  # saved gateways' session tokens and OAuth sign-ins
    ".room-link-grant-secret",  # signs RoomLink grants (gateway.hosted_room_peer)
    "shared/nous_auth.json", "nous_auth.json",  # the Nous login every profile shares, and its older place
    "google_chat_user_token.json", "google_chat_user_client_secret.json", "google_chat_user_oauth_pending.json",
    "proxy/management.token", "proxy/ca.key",  # iron-proxy's API key and the CA key sandboxes trust
)
# Read-denied like the stores above, but the docs have the user write this one by hand, so the agent may
# still create or edit it on request (as auth.json and config.yaml, #45947).
USER_WRITTEN_TOKEN_FILES = ("slack_tokens.json",)
# A gateway store or any copy beside it (``.corrupt-<ms>``, ``.bak``), matched on the case-folded name. A template
# is no copy. Narrower than the export scrub's pattern, which may drop a file too many: these guards block the user.
GATEWAY_STORE_COPY_RE = re.compile(
    rf"(?:{'|'.join(map(re.escape, GATEWAY_CONNECTION_STORES))})(?:\.(?!(?:example|sample|template)$).+)?")


def gateway_store_copies(root: Path) -> list[Path]:
    """The saved-gateways stores present in *root* with the ``.corrupt-<ms>`` copies kept beside them,
    which hold the same tokens under a name no fixed list can carry."""
    with suppress(OSError):
        return [path for path in root.iterdir() if GATEWAY_STORE_COPY_RE.fullmatch(path.name.casefold())]
    return []
