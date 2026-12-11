"""Mattermost explicit channel[:thread] ids and native media dispatch."""

import re

from gateway.platforms.send_targets import NOT_EXPLICIT, StandaloneSendPolicy, regex_groups_parser

_parse_ids = regex_groups_parser(re.compile(r"^\s*([A-Za-z0-9]{26})(?::([A-Za-z0-9]{26}))?\s*$"))


def parse_target(ref):
    """Malformed ids and #names must use the directory, never the generic numeric rule."""
    return _parse_ids(ref) or NOT_EXPLICIT


SEND_ENTRY_KWARGS = {
    "target_ref_syntax_fn": parse_target,
    "standalone_send": StandaloneSendPolicy(media_via_adapter=True),
}
