import sqlite3
from contextlib import closing

from test_room_replay import event, execute, fixture, room, sql


def test_dormant_projection_applies_stored_stop(tmp_path):
    path = fixture(tmp_path)
    room(path, "local", 1, cursor=0, stamp=1, owner="install:" + "1" * 32)
    event(path, "local", 1, "room.stop_requested", "stop", {})
    (tmp_path / "install_id").write_text("1" * 32)
    with closing(sqlite3.connect(":memory:")) as oracle:
        oracle.executescript("""
            CREATE TABLE hosted_room_policy_cursors(
                room_id PRIMARY KEY, through_seq, stopped_through_seq, updated_at);
            INSERT INTO hosted_room_policy_cursors VALUES ('local',0,0,0);
        """)
        # v2026.8.31:gateway/hosted_room_policy_checkpoint.py:428-439,507-519.
        oracle.execute("""UPDATE hosted_room_policy_cursors
            SET stopped_through_seq=MAX(stopped_through_seq, ?) WHERE room_id=?""", (1, "local"))
        oracle.execute("""UPDATE hosted_room_policy_cursors
            SET through_seq=?, updated_at=? WHERE room_id=?""", (1, 2.0, "local"))
        expected = oracle.execute("SELECT * FROM hosted_room_policy_cursors").fetchall()
    execute(tmp_path, "0.21.0")
    assert sql(path, "SELECT * FROM hosted_room_policy_cursors") == expected
