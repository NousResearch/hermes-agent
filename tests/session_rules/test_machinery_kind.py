"""The kind machinery decisions read: a plugin notice's ``hidden`` row classifies as internal_notification."""

import pytest

from gateway.response_filters import is_machinery_display_kind
from gateway.session_display import HIDDEN
from session_rules.display_kinds import MACHINERY_DISPLAY_KINDS
from session_rules.machinery_kind import PLUGIN_NOTICE_METADATA_KEY, effective_machinery_kind

MARKED = {PLUGIN_NOTICE_METADATA_KEY: True}


def test_a_marked_hidden_row_classifies_as_machinery():
    kind = effective_machinery_kind(HIDDEN, MARKED)

    assert is_machinery_display_kind(kind)
    assert kind in MACHINERY_DISPLAY_KINDS


@pytest.mark.parametrize("display_kind, metadata", [
    (HIDDEN, None),
    (HIDDEN, {}),
    (HIDDEN, {"title_preview": "x"}),
    (HIDDEN, {PLUGIN_NOTICE_METADATA_KEY: False}),
    (HIDDEN, {PLUGIN_NOTICE_METADATA_KEY: "true"}),
    (HIDDEN, {PLUGIN_NOTICE_METADATA_KEY: 1}),
    (None, MARKED),
    ("auto_continue", MARKED),
    ("internal_notification", MARKED),
    ("process_complete", None),
])
def test_only_a_hidden_row_carrying_the_exact_marker_is_reclassified(display_kind, metadata):
    assert effective_machinery_kind(display_kind, metadata) == display_kind
    assert is_machinery_display_kind(effective_machinery_kind(display_kind, metadata)) == is_machinery_display_kind(
        display_kind)
