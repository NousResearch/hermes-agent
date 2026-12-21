"""send_message declarations for the Mattermost ``PlatformEntry`` (kept out of the adapter module)."""

import re

from gateway.platforms.send_targets import regex_groups_parser

# Mattermost channel and post ids are 26-char lowercase alphanumeric. "<channel_id>[:<root_post_id>]"
# targets a thread (the adapter resolves the root post id via _resolve_root_id). The thread form must
# parse here, before cron's pass_unresolved_references hands the composite to the adapter as the
# channel_id — every post would 403 with api.context.permissions.
_SEND_TARGET_RE = re.compile(r"^\s*([a-z0-9]{26})(?::([a-z0-9]{26}))?\s*$")

SEND_ENTRY_KWARGS = {
    "target_ref_syntax_fn": regex_groups_parser(_SEND_TARGET_RE),
}
