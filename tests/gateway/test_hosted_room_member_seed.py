"""Room create seeds a local member's label from its own profile title — the three fields the
desktop label picker reads, in its order — while a client-supplied label survives untouched and a
peer member keeps only what rode the wire. Without the seed, a room created through a client that
didn't know the titles stores bare handles; with a title-derived seed on peer rows, two members
whose profile names collide would render as one person again (the bug Murmur #70 fixed)."""

import json

from gateway.hosted_room_discussion import DiscussionMember, member_records


def _member(member_id="m-default", profile="default", handle="nico", display_name="", target=None):
    return DiscussionMember(member_id, profile, handle, display_name, target)


def _profile(tmp_path, monkeypatch, **yaml):
    """Point ``get_profile_dir`` at a tmp profile home carrying ``yaml`` keys."""
    if yaml:
        (tmp_path / "profile.yaml").write_text(
            "\n".join(f"{key}: {json.dumps(value) if isinstance(value, (dict, list)) else value}"
                      for key, value in yaml.items()) + "\n")
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: tmp_path)
    return tmp_path


def test_a_local_member_without_a_label_gets_the_profile_title(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, display_name="Vega")
    (record,) = member_records([_member()])
    assert record["display_name"] == "Vega"


def test_a_label_that_rode_the_wire_survives_verbatim(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, display_name="Vega")
    (record,) = member_records([_member(display_name="Alice")])
    assert record["display_name"] == "Alice"


def test_the_bot_mode_title_wins_over_the_display_name_the_way_the_picker_reads_it(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, display_name="Vega",
             ui_meta={"hermes-bots": {"title": "Nico"}})
    (record,) = member_records([_member()])
    assert record["display_name"] == "Nico"


def test_a_peer_member_keeps_only_what_rode_the_wire(tmp_path, monkeypatch):
    # The peer's title lives on its own install; deriving it here from a colliding local profile
    # would paint two people as one — the original both-say-the-same-name bug, server side.
    _profile(tmp_path, monkeypatch, display_name="Vega")
    peer = _member(member_id="m-alice", handle="alice",
                   target={"kind": "peer", "peer_id": "alice", "installation_id": "i-2",
                           "profile": "default", "capability_digest": "abc"})
    (record,) = member_records([peer])
    assert "display_name" not in record
    assert record["target"]["kind"] == "peer"


def test_an_untitled_profile_stores_no_label_and_clients_keep_their_fallbacks(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch)  # a profile home with no profile.yaml at all
    (record,) = member_records([_member()])
    assert "display_name" not in record


def test_a_second_member_is_not_touched_by_the_first_ones_seed(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, display_name="Vega")
    records = member_records([_member(), _member(member_id="m-other", handle="romey",
                                                 display_name="Brown Eyes")])
    assert [r.get("display_name") for r in records] == ["Vega", "Brown Eyes"]
