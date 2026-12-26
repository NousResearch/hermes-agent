"""``_dm_chat_id_variants``: each DM spelling resolves to the other (mirror lookup hook).

iMessage DMs are keyed ``any;-;+E.164`` inbound but ``PHOTON_HOME_CHANNEL`` often carries the
bare E.164 the sidecar accepts for sends; the delivery-mirror lookup matches chat ids exactly,
so the platform declares both spellings as variants of one conversation.
"""
from plugins.platforms.photon.adapter import _dm_chat_id_variants

PHONE = "+447700900123"  # Ofcom drama-reserved range; test-only, not a real subscriber


def test_guid_maps_to_bare_phone():
    assert _dm_chat_id_variants(f"any;-;{PHONE}") == [PHONE]


def test_bare_phone_maps_to_guid():
    assert _dm_chat_id_variants(PHONE) == [f"any;-;{PHONE}"]


def test_group_id_maps_to_nothing():
    assert _dm_chat_id_variants("iMessage;-;g-opaque-group-guid") == []


def test_empty_and_junk_map_to_nothing():
    assert _dm_chat_id_variants("") == []
    assert _dm_chat_id_variants("+not-a-number") == []
    assert _dm_chat_id_variants("any;-;group-guid") == []