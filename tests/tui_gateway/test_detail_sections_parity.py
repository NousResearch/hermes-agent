"""The details-section set is authored in three modules — the completion layer, the
gateway server (shared with the legacy sidecar) and the shared owner. They must
accept exactly the same names, or a command that works when typed silently
disappears from completion: the drift that hid `diffs`."""

from gateway.session_tui_config import _DETAIL_SECTIONS as OWNER_SECTIONS
from tui_gateway.command_discovery import _DETAILS_SECTIONS as COMPLETION_SECTIONS
from tui_gateway.server import _DETAIL_SECTION_NAMES as SERVER_SECTIONS


def test_every_details_section_list_agrees():
    assert set(OWNER_SECTIONS) == set(SERVER_SECTIONS) == set(COMPLETION_SECTIONS)


def test_diffs_is_accepted_and_offered_everywhere():
    assert "diffs" in OWNER_SECTIONS
    assert "diffs" in SERVER_SECTIONS
    assert "diffs" in COMPLETION_SECTIONS
