"""``hermes profile rename`` moves the agent's seats in every group chat of the installation, and only its own."""
import contextlib
import json
import os
from pathlib import Path

import pytest

import hermes_yaml as yaml
import session_rules.hosted_rename as rename_rules
from gateway.hosted_rooms import local_authority_gateway_id
from gateway.session_hosted_member_homes import rename_under_way
from hermes_cli import profiles
from hermes_cli.config_backend import read_config_doc
from hermes_cli.profile_identity import _migrate_group_seats, repair_group_seats
from persistence_assembly import open_persistence, profile_scope


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("scout", "owner"):
        _profile(home, name)
    return home


def _profile(root, name):
    home = root / "profiles" / name
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n")
    return home


def _group(home, room_id, *names):
    members = [{"member_id": f"seat-{name}", "profile": name, "handle": name, "target": {"kind": "local", "profile": name}}
               for name in names]
    with open_persistence(profile_scope(home=home)) as store:
        store.hosted_rooms.create_room(placement="profile", room_id=room_id, name="Group", members=members,
                                       authority_gateway_id=local_authority_gateway_id())


def _seats(home, room_id):
    with open_persistence(profile_scope(home=home)) as store:
        room = store.hosted_rooms.room_state(placement="profile", room_id=room_id)
    return {member["member_id"]: member["profile"] for member in room["members"]}


def test_rename_moves_the_seat_in_the_default_its_own_and_a_sibling_profile_s_groups(root):
    config = root / "profiles" / "owner" / "config.yaml"
    old_home = root / "profiles" / "scout"
    config.write_text(json.dumps({"hosted_rooms": {"profiles": {"scout": str(old_home), "other": "/elsewhere"}}}))
    for home in (root, old_home, root / "profiles" / "owner"):
        _group(home, "room", "scout", "owner")

    renamed = profiles.rename_profile("scout", "ranger")

    for home in (root, renamed, root / "profiles" / "owner"):
        assert _seats(home, "room") == {"seat-scout": "ranger", "seat-owner": "owner"}
    assert read_config_doc(config)["hosted_rooms"]["profiles"] == {"ranger": str(renamed), "other": "/elsewhere"}


def test_the_seat_of_a_deleted_agent_with_the_new_name_leaves_the_group_as_it_was_until_it_is_removed(root, capsys):
    _profile(root, "ranger")
    _group(root, "room", "scout", "ranger", "owner")
    profiles.delete_profile("ranger", yes=True)
    profiles.rename_profile("scout", "ranger")
    assert _seats(root, "room") == {"seat-scout": "scout", "seat-ranger": "ranger", "seat-owner": "owner"}
    told = capsys.readouterr().err
    assert "'Group' already has a seat for ranger" in told and "hermes profile migrate-identity scout ranger" in told
    assert not rename_under_way("scout", None)  # its turns fail at once instead of holding the group's queue

    with open_persistence(profile_scope(home=root)) as store:
        repair_group_seats(store)
        room = store.hosted_rooms.room_state(placement="profile", room_id="room")
        assert "scout" in [member["profile"] for member in room["members"]]
        store.hosted_rooms.replace_members(
            placement="profile", room_id="room", event_id="edit", ready=True,
            members=[member for member in room["members"] if member["member_id"] != "seat-ranger"],
            expected_revision=room["revision"], expected_latest_seq=room["latest_seq"],
            authority_gateway_id=room["authority_gateway_id"], authority_epoch=room["authority_epoch"])
    assert _migrate_group_seats("scout", "ranger") is True
    assert _seats(root, "room") == {"seat-scout": "ranger", "seat-owner": "owner"}


def _config(home, *, standalone=False, **profiles):
    (home / "config.yaml").write_text(json.dumps(
        {"gateway": {"standalone": standalone}, "hosted_rooms": {"profiles": {k: str(v) for k, v in profiles.items()}}}))


def _member_session(home, target_home, profile):
    """What a member's store keeps of a group in *home*: the binding of the session it answers from."""
    binding = {"source_home": str(home), "owner": "alice", "target_home": str(target_home),
               "selector": {"room_id": "room", "member_id": "seat-scout", "profile": profile}}
    return json.dumps(binding, sort_keys=True)


@pytest.mark.parametrize("standalone, seat", [(True, "scout"), (False, "ranger")])
def test_an_entry_for_the_old_name_decides_only_where_the_gateway_uses_it(root, tmp_path, standalone, seat):
    """A gateway of its own reaches another home by that entry; one that serves the renamed profile ignores it."""
    owner = root / "profiles" / "owner"
    _config(owner, standalone=standalone, scout=tmp_path / "else" / "scout")
    _group(owner, "room", "scout")
    profiles.rename_profile("scout", "ranger")
    assert _seats(owner, "room") == {"seat-scout": seat}
    assert read_config_doc(owner / "config.yaml")["hosted_rooms"]["profiles"] == {"scout": str(tmp_path / "else" / "scout")}


def test_a_mapped_path_is_read_as_the_gateway_reads_it(root):
    owner = root / "profiles" / "owner"
    (owner / ".env").write_text(f"AGENT_HOMES={root / 'profiles'}\n")
    _config(owner, standalone=True, scout="${AGENT_HOMES}/scout")
    _group(owner, "room", "scout")
    renamed = profiles.rename_profile("scout", "ranger")
    assert _seats(owner, "room") == {"seat-scout": "ranger"}
    assert read_config_doc(owner / "config.yaml")["hosted_rooms"]["profiles"] == {"ranger": str(renamed)}


def test_an_entry_for_the_new_name_keeps_the_seat_but_not_the_session_data(root, tmp_path, capsys):
    scout, elsewhere = root / "profiles" / "scout", tmp_path / "else" / "ranger"
    _config(scout, standalone=True, ranger=elsewhere)
    _group(scout, "room", "scout")
    with open_persistence(profile_scope(home=scout)) as store:
        store.hosted_rooms.bind_transport(epoch=store.runtime.begin_epoch(instance_id="old"), session_id="kept",
                                          binding=_member_session(root, scout, "scout"))
    renamed = profiles.rename_profile("scout", "ranger")
    assert _seats(renamed, "room") == {"seat-scout": "scout"}
    assert read_config_doc(renamed / "config.yaml")["hosted_rooms"]["profiles"] == {"ranger": str(elsewhere)}
    told = capsys.readouterr().err
    assert "hosted_rooms.profiles.ranger" in told and "hermes profile migrate-identity scout ranger" in told
    with open_persistence(profile_scope(home=renamed)) as store:
        assert store.hosted_rooms.transport_binding("kept") == _member_session(root, renamed, "ranger")

    _config(renamed, standalone=True)
    assert _migrate_group_seats("scout", "ranger") is True
    assert _seats(renamed, "room") == {"seat-scout": "ranger"}


def test_a_store_a_gateway_owns_is_left_to_that_gateway(root, monkeypatch, capsys):
    from gateway.runtime_ownership import ProfileOwnership
    owner = root / "profiles" / "owner"
    _group(owner, "room", "scout")
    gateway = ProfileOwnership()
    gateway.reserve([owner])
    asked = []

    def ask(home, verb, *, params, timeout):
        asked.append((home, verb, params))
        return (None, True, "unknown verb") if len(asked) == 1 else ({"moved": 1, "left": []}, True, None)

    monkeypatch.setattr("gateway.control_socket.query_gateway_control_response", ask)
    try:
        profiles.rename_profile("scout", "ranger")
        assert asked == [(owner, "migrate-group-seats", {"home": str(owner), "old": "scout", "new": "ranger"})]
        assert "its running gateway did not move them (unknown verb)" in capsys.readouterr().err
        assert _seats(owner, "room") == {"seat-scout": "scout"}  # never written around its owner
        assert _migrate_group_seats("scout", "ranger") is True
    finally:
        gateway.release(owner)


def test_a_failed_move_leaves_the_group_as_it_was_and_the_retry_moves_it(root, monkeypatch, capsys):
    _group(root, "room", "scout", "owner")
    real = rename_rules.renamed_meta

    def crash(rows, rename, *, home, seats, **kw):
        if list(seats):  # the seats, their event and the tasks are written; the recorded homes are not
            raise RuntimeError("crashed")
        return real(rows, rename, home=home, seats=seats, **kw)

    with monkeypatch.context() as broken:
        broken.setattr("persistence.sqlite.gateway.hosted_rooms.renamed_meta", crash)
        profiles.rename_profile("scout", "ranger")
    assert _seats(root, "room")["seat-scout"] == "scout"
    with open_persistence(profile_scope(home=root)) as store:
        assert store.hosted_rooms.room_state(placement="profile", room_id="room")["latest_seq"] == 0
    assert "hermes profile migrate-identity scout ranger" in capsys.readouterr().err

    assert _migrate_group_seats("scout", "ranger") is True
    assert _seats(root, "room")["seat-scout"] == "ranger"


def test_a_late_retry_never_moves_the_seat_of_a_new_agent_on_the_old_name(root):
    profiles.rename_profile("scout", "ranger")
    profiles.create_profile("scout", no_alias=True, no_skills=True)
    _group(root, "room", "scout")
    _migrate_group_seats("scout", "ranger")
    assert _seats(root, "room") == {"seat-scout": "scout"}


def test_a_turn_waits_only_while_its_member_is_being_renamed(root):
    old_home = (root / "profiles" / "scout").resolve()
    assert not rename_under_way("scout", old_home) and not rename_under_way("scout", None)
    renamed = profiles.rename_profile("scout", "ranger")
    assert rename_under_way("scout", old_home) and rename_under_way("scout", None)  # draining, then gone
    assert rename_under_way("ranger", None) and not rename_under_way("ranger", renamed.resolve())
    assert not rename_under_way("scout", root / "elsewhere") and not rename_under_way("no.such/name", root)
    for path in (root / "profiles" / ".deleted" / "scout", renamed / "profile.yaml"):
        os.utime(path, (1, 1))
    assert not rename_under_way("scout", None) and not rename_under_way("ranger", None)


def _deleted(root):
    from hermes_constants import mark_named_profile_deleted
    mark_named_profile_deleted(root / "profiles" / "scout")


@pytest.mark.parametrize("prepare, seat", [
    pytest.param(lambda root: None, "ranger", id="renamed"),
    pytest.param(lambda root: profiles.write_profile_meta(root / "profiles" / "owner", previous_names=["scout"]), "scout",
                 id="two agents had the name"),
    pytest.param(lambda root: _profile(root, "scout"), "scout", id="a new agent has the name"),
    pytest.param(lambda root: _profile(root, "scout").chmod(0), "scout", id="a new agent has the name, unreadable"),
    pytest.param(_deleted, "scout", id="its last agent was deleted"),
    pytest.param(lambda root: (root / "profiles" / "owner" / "profile.yaml").write_text("previous_names: [scout"), "scout",
                 id="a profile's metadata is damaged"),
    pytest.param(lambda root: (_config(root / "profiles" / "ranger", standalone=True), _config(root, scout=root.parent / "scout")),
                 "scout", id="the name is mapped to another home"),
])
def test_start_up_repairs_only_a_seat_with_one_possible_owner(root, prepare, seat):
    _group(root, "room", "scout")
    (root / "profiles" / "scout").rename(root / "profiles" / "ranger")
    profiles.write_profile_meta(root / "profiles" / "ranger", previous_names=["scout"])
    prepare(root)
    with open_persistence(profile_scope(home=root)) as store, contextlib.suppress(PermissionError, yaml.YAMLError):
        repair_group_seats(store)  # the gateway logs what this raises, and starts
    if (home := root / "profiles" / "scout").exists():
        home.chmod(0o700)
    assert _seats(root, "room") == {"seat-scout": seat}
