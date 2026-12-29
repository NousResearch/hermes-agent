"""Tests for the shared delegation board (agent/delegation_board.py)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from agent import delegation_board as board


@pytest.fixture(autouse=True)
def _board_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def test_board_path_is_scoped_and_sanitized(tmp_path):
    path = board.board_path("batch/../weird id")
    assert path.parent == tmp_path / "delegation-boards"
    assert path.name == "batch_.._weird_id.jsonl"
    with pytest.raises(ValueError):
        board.board_path("")


def test_post_numbers_entries_and_lists_newest_last():
    one = board.post("first note", batch_id="b1", author="alpha", kind="finding")
    two = board.post("second note", batch_id="b1", author="beta")
    assert (one["n"], two["n"]) == (1, 2)
    assert board.entry_label(one) == "G1"
    assert one["kind"] == "finding" and two["kind"] == "note"
    assert one["ts"].endswith("+00:00")
    listed = board.entries("b1")
    assert [entry["text"] for entry in listed] == ["first note", "second note"]
    assert [entry["text"] for entry in board.entries("b1", limit=1)] == ["second note"]
    assert board.entries("b1", limit=0) == []
    assert board.entries("other-batch") == []


def test_post_dedupes_identical_kind_and_text_per_board():
    first = board.post("same finding", batch_id="b1", author="alpha", kind="finding")
    again = board.post("same finding", batch_id="b1", author="beta", kind="finding")
    other_kind = board.post("same finding", batch_id="b1", author="alpha", kind="note")
    assert again["n"] == first["n"] == 1
    assert other_kind["n"] == 2
    assert len(board.entries("b1")) == 2
    # The same text on another batch's board is a different board.
    assert board.post("same finding", batch_id="b2", kind="finding")["n"] == 1


def test_post_caps_text_and_rejects_blank_and_unknown_kind():
    long_entry = board.post("x" * 600, batch_id="b1")
    assert len(long_entry["text"]) == board.MAX_TEXT_CHARS == 500
    with pytest.raises(ValueError):
        board.post("   ", batch_id="b1")
    with pytest.raises(ValueError):
        board.post("text", batch_id="b1", kind="rant")


def test_board_drops_oldest_beyond_the_entry_cap_without_reusing_numbers(monkeypatch):
    monkeypatch.setattr(board, "MAX_ENTRIES", 3)
    for index in range(5):
        board.post(f"entry {index}", batch_id="b1")
    remaining = board.entries("b1")
    assert [entry["n"] for entry in remaining] == [3, 4, 5]
    assert [entry["text"] for entry in remaining] == ["entry 2", "entry 3", "entry 4"]
    assert board.post("entry 5", batch_id="b1")["n"] == 6


def test_search_matches_all_terms_case_insensitively_newest_last():
    board.post("Roof leak on the north slope", batch_id="b1", kind="finding")
    board.post("The leak is near the roof drain", batch_id="b1", kind="finding")
    board.post("Unrelated gutter note", batch_id="b1")
    hits = board.search("b1", "LEAK roof")
    assert [hit["n"] for hit in hits] == [1, 2]
    assert [hit["n"] for hit in board.search("b1", "leak roof", limit=1)] == [2]
    assert board.search("b1", "  ") == []
    assert board.search("b1", "leak missingterm") == []


def test_claim_returns_entry_and_conflicts_with_other_authors():
    entry, conflicts = board.claim("b1", "north slope leak", "alpha", ttl_minutes=30)
    assert entry["kind"] == "claim" and entry["text"] == "north slope leak"
    assert entry["ttl_minutes"] == 30 and conflicts == []

    mine, conflicts = board.claim("b1", "North Slope Leak", "alpha", ttl_minutes=45)
    assert conflicts == []  # same author re-claiming is not a conflict
    _, conflicts = board.claim("b1", "north slope leak", "beta")
    assert conflicts and conflicts[0]["author"] == "alpha"
    assert conflicts[0]["subject"] == "North Slope Leak"  # alpha's latest wording
    assert conflicts[0]["expires"] == (
        datetime.fromisoformat(mine["ts"]) + timedelta(minutes=45)
    ).astimezone(UTC).isoformat(timespec="seconds")

    claims = {claim["author"]: claim for claim in board.active_claims("b1")}
    assert set(claims) == {"alpha", "beta"}  # re-claim by alpha deduped to one
    assert claims["beta"]["subject"] == "north slope leak"


def test_claims_expire_outside_their_ttl_and_expired_ones_do_not_conflict():
    board.claim("b1", "south slope", "alpha", ttl_minutes=30)
    before = board.active_claims("b1")
    assert [claim["author"] for claim in before] == ["alpha"]
    expired_at = datetime.now(UTC) + timedelta(minutes=31)
    assert board.active_claims("b1", now=expired_at) == []
    still_short = board.claim("b1", "other subject", "alpha", ttl_minutes=300)
    assert still_short[1] == []
    later = datetime.now(UTC) + timedelta(minutes=60)
    active = board.active_claims("b1", now=later)
    assert [claim["subject"] for claim in active] == ["other subject"]


def test_claim_validates_author_ttl_and_subject():
    with pytest.raises(ValueError):
        board.claim("b1", "subject", "")
    with pytest.raises(ValueError):
        board.claim("b1", "subject", "alpha", ttl_minutes=0)
    with pytest.raises(ValueError):
        board.claim("b1", "   ", "alpha")
    with pytest.raises(ValueError):
        board.claim("b1", "subject", "alpha", ttl_minutes="soon")


def test_corrupt_lines_are_skipped_and_board_stays_readable():
    path = board.board_path("b1")
    board.post("good entry", batch_id="b1")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("{not json\n")
    assert [entry["text"] for entry in board.entries("b1")] == ["good entry"]
    assert board.post("after corrupt", batch_id="b1")["n"] == 2


def test_parallel_posts_do_not_lose_entries_or_reuse_numbers():
    from concurrent.futures import ThreadPoolExecutor

    def write(index: int) -> int:
        return board.post(f"worker {index}", batch_id="b1", author=f"w{index}")["n"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        numbers = list(pool.map(write, range(12)))
    assert sorted(numbers) == list(range(1, 13))
    stored = board.entries("b1", limit=100)
    assert len(stored) == 12
    assert json.loads(json.dumps(stored)) == stored


def test_a_shorter_renewal_supersedes_the_longer_claim_once_it_expires(monkeypatch):
    clock = {"now": datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)}
    monkeypatch.setattr(board, "_now", lambda: clock["now"])
    board.claim("b1", "task", "alpha", ttl_minutes=30)
    clock["now"] += timedelta(minutes=1)
    board.claim("b1", "TASK", "alpha", ttl_minutes=1)
    clock["now"] += timedelta(minutes=2)
    assert board.active_claims("b1") == []
    _, conflicts = board.claim("b1", "task", "beta")
    assert conflicts == []


def test_history_trimming_does_not_evict_a_live_claim(monkeypatch):
    monkeypatch.setattr(board, "MAX_ENTRIES", 5)
    board.claim("b1", "task", "alpha", ttl_minutes=1440)
    for index in range(12):
        board.post(f"unrelated note {index}", batch_id="b1", author="beta")
    assert [claim["author"] for claim in board.active_claims("b1")] == ["alpha"]
    _, conflicts = board.claim("b1", "task", "gamma")
    assert [claim["author"] for claim in conflicts] == ["alpha"]


def test_claim_register_capacity_refuses_a_new_claim_explicitly(monkeypatch):
    monkeypatch.setattr(board, "MAX_ACTIVE_CLAIMS", 2)
    board.claim("b1", "one", "alpha")
    board.claim("b1", "two", "alpha")
    with pytest.raises(ValueError, match="claim register is full"):
        board.claim("b1", "three", "alpha")
    board.claim("b1", "one", "alpha")  # refreshing an existing lease is not new admission


def test_home_pins_the_board_file_outside_ambient_hermes_home(tmp_path):
    shared = tmp_path / "parent-profile"
    board.post("shared finding", batch_id="b1", author="alpha", home=shared)
    assert board.entries("b1", home=shared)[0]["text"] == "shared finding"
    assert board.entries("b1") == []  # ambient HERMES_HOME is another profile
    assert board.board_path("b1", home=shared).parent == shared / "delegation-boards"


def test_an_unreadable_claim_register_fails_the_claim_instead_of_clearing_it():
    """Only genuine absence means empty. An existing register that cannot be read
    must fail the operation explicitly, preserving the live leases it could not see."""
    board.claim("b1", "task", "alpha", ttl_minutes=1440)
    register = board._claims_path("b1")
    register.chmod(0)
    try:
        with pytest.raises(ValueError, match="unreadable"):
            board.claim("b1", "task", "beta")
        with pytest.raises(ValueError, match="unreadable"):
            board.active_claims("b1")
    finally:
        register.chmod(0o644)
    assert [claim["author"] for claim in board.active_claims("b1")] == ["alpha"]


def test_a_malformed_claim_register_is_not_read_as_empty():
    board.claim("b1", "task", "alpha", ttl_minutes=1440)
    board._claims_path("b1").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed"):
        board.claim("b1", "other", "beta")
    assert board._claims_path("b1").read_text(encoding="utf-8") == "{not json"


def test_a_claim_is_one_atomic_register_write_projected_into_history():
    """The register is the only store a claim writes: history projects it."""
    entry, conflicts = board.claim("b1", "task", "alpha", ttl_minutes=60)
    assert (entry["n"], entry["kind"], conflicts) == (1, "claim", [])
    path = board.board_path("b1")
    assert not path.exists()  # no JSONL line was appended for the claim
    listed = board.entries("b1")
    assert [(item["n"], item["kind"], item["text"]) for item in listed] == [
        (1, "claim", "task")
    ]
    assert listed[0]["author"] == "alpha" and listed[0]["ttl_minutes"] == 60
    assert [item["n"] for item in board.search("b1", "task")] == [1]
    # a note after a claim takes the next number past the projected entry
    note = board.post("follow-up", batch_id="b1", author="beta")
    assert note["n"] == 2
    assert [item["n"] for item in board.entries("b1")] == [1, 2]


def test_a_failed_claim_register_write_publishes_no_entry_and_no_lease():
    """Failing the claim's only write leaves a coherent rejected attempt."""
    register = board._claims_path("b1")
    register.parent.mkdir(parents=True, exist_ok=True)
    staging = register.with_suffix(".claims.json.tmp")
    staging.mkdir()
    with pytest.raises(OSError):
        board.claim("b1", "task", "alpha", ttl_minutes=1440)
    assert board.entries("b1") == []
    assert board.active_claims("b1") == []
    staging.rmdir()
    entry, conflicts = board.claim("b1", "task", "alpha", ttl_minutes=1440)
    assert (entry["n"], conflicts) == (1, [])
    assert [item["text"] for item in board.entries("b1")] == ["task"]
    assert [claim["author"] for claim in board.active_claims("b1")] == ["alpha"]


@pytest.mark.parametrize(
    "damaged",
    [
        {"claims": [None]},
        {"claims": ["not-a-record"]},
        {"claims": [{"n": 1, "author": "alpha", "subject": "task", "ttl_minutes": 1440}]},
        {
            "claims": [
                {
                    "n": 1,
                    "author": "alpha",
                    "subject": "task",
                    "ts": "not-a-time",
                    "ttl_minutes": 1440,
                }
            ]
        },
        {
            "claims": [
                {
                    "author": "alpha",
                    "subject": "task",
                    "ts": "2026-01-01T00:00:00+00:00",
                    "ttl_minutes": 1440,
                }
            ]
        },
        {
            "claims": [
                {
                    "n": 1,
                    "author": "alpha",
                    "subject": "task",
                    "ts": "2026-01-01T00:00:00+00:00",
                    "ttl_minutes": "soon",
                }
            ]
        },
    ],
)
def test_a_damaged_claim_record_fails_closed_instead_of_reissuing_its_number(damaged):
    """F4a residual: one damaged lease row is unknown authoritative state."""
    board.claim("b1", "task", "alpha", ttl_minutes=1440)
    register = board._claims_path("b1")
    raw = json.dumps(damaged)
    register.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="malformed"):
        board.claim("b1", "task", "beta")
    with pytest.raises(ValueError, match="malformed"):
        board.active_claims("b1")
    with pytest.raises(ValueError, match="malformed"):
        board.entries("b1")
    assert register.read_text(encoding="utf-8") == raw


def test_expired_lease_pruning_keeps_recent_claim_history(monkeypatch):
    """Pruning occupancy must not erase the board's recent claim history."""
    clock = {"now": datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)}
    monkeypatch.setattr(board, "_now", lambda: clock["now"])
    first, _ = board.claim("b1", "alpha subject", "alpha", ttl_minutes=1)
    assert first["n"] == 1
    finding = board.post("alpha finding", batch_id="b1", author="alpha", kind="finding")
    assert finding["n"] == 2
    clock["now"] += timedelta(minutes=2)
    third, conflicts = board.claim("b1", "beta subject", "beta", ttl_minutes=30)
    assert (third["n"], conflicts) == (3, [])
    listed = board.entries("b1")
    assert [(item["n"], item["kind"]) for item in listed] == [
        (1, "claim"),
        (2, "finding"),
        (3, "claim"),
    ]
    assert [hit["n"] for hit in board.search("b1", "alpha subject")] == [1]
    active = board.active_claims("b1")
    assert [(claim["author"], claim["subject"]) for claim in active] == [
        ("beta", "beta subject")
    ]
    register = json.loads(board._claims_path("b1").read_text(encoding="utf-8"))
    assert [record["n"] for record in register["claims"]] == [3]
    assert [record["n"] for record in register["history"]] == [1, 3]


def test_renewal_supersedes_the_lease_but_keeps_both_generations_in_history(monkeypatch):
    clock = {"now": datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)}
    monkeypatch.setattr(board, "_now", lambda: clock["now"])
    first, _ = board.claim("b1", "task", "alpha", ttl_minutes=30)
    board.post("progress note", batch_id="b1", author="alpha")
    clock["now"] += timedelta(minutes=2)
    third, _ = board.claim("b1", "TASK", "alpha", ttl_minutes=30)
    assert (first["n"], third["n"]) == (1, 3)
    assert [item["n"] for item in board.entries("b1")] == [1, 2, 3]
    assert [hit["n"] for hit in board.search("b1", "task")] == [1, 3]
    assert [claim["author"] for claim in board.active_claims("b1")] == ["alpha"]
    register = json.loads(board._claims_path("b1").read_text(encoding="utf-8"))
    assert [record["n"] for record in register["claims"]] == [3]
    assert [record["n"] for record in register["history"]] == [1, 3]


def _contradictory_register(shape: str) -> dict:
    """A register whose rows are each valid-shaped but contradict one another."""
    _entry, _conflicts = board.claim("b1", "task", "alpha", ttl_minutes=1440)
    register = board._claims_path("b1")
    data = json.loads(register.read_text(encoding="utf-8"))
    lease = dict(data["claims"][0])
    other = dict(lease, subject="other subject")
    mutations = {
        "duplicate_history_number": {"history": [lease, other]},
        "duplicate_claims_number": {"claims": [lease, other]},
        "history_disagrees": {"history": [dict(lease, subject="different subject")]},
        "empty_history": {"history": []},
    }
    data.update(mutations[shape])
    return data


@pytest.mark.parametrize(
    "shape",
    [
        "duplicate_history_number",
        "duplicate_claims_number",
        "history_disagrees",
        "empty_history",
    ],
)
def test_a_contradictory_claim_register_fails_closed(shape):
    """Row validation is not register consistency: unique G identity within
    each projection, identical overlapping records, and no live lease missing
    from a history that was never trimmed."""
    data = _contradictory_register(shape)
    register = board._claims_path("b1")
    raw = json.dumps(data)
    register.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="malformed"):
        board.claim("b1", "other", "beta")
    with pytest.raises(ValueError, match="malformed"):
        board.active_claims("b1")
    with pytest.raises(ValueError, match="malformed"):
        board.entries("b1")
    with pytest.raises(ValueError, match="malformed"):
        board.search("b1", "task")
    assert register.read_text(encoding="utf-8") == raw


def test_a_live_claim_trimmed_from_a_full_history_window_still_holds(monkeypatch):
    """A live lease missing from history is legitimate only when the bounded
    retention window really evicted it."""
    monkeypatch.setattr(board, "MAX_ENTRIES", 3)
    board.claim("b1", "old subject", "alpha", ttl_minutes=1440)
    for subject in ("one", "two", "three"):
        board.claim("b1", subject, "beta", ttl_minutes=1440)
    register = json.loads(board._claims_path("b1").read_text(encoding="utf-8"))
    assert [record["n"] for record in register["claims"]] == [1, 2, 3, 4]
    assert [record["n"] for record in register["history"]] == [2, 3, 4]
    active = board.active_claims("b1")
    assert [claim["subject"] for claim in active].count("old subject") == 1
    entry, conflicts = board.claim("b1", "new subject", "gamma", ttl_minutes=1440)
    assert (entry["n"], conflicts) == (5, [])
    assert [item["n"] for item in board.entries("b1")] == [3, 4, 5]


def test_a_legacy_register_without_history_projects_its_leases():
    entry, _ = board.claim("b1", "task", "alpha", ttl_minutes=1440)
    register = board._claims_path("b1")
    lease = json.loads(register.read_text(encoding="utf-8"))["claims"][0]
    register.write_text(json.dumps({"claims": [lease]}), encoding="utf-8")
    assert [item["n"] for item in board.entries("b1")] == [entry["n"]]
    assert [claim["author"] for claim in board.active_claims("b1")] == ["alpha"]


def test_the_logical_board_view_bounds_search_and_list_together(monkeypatch):
    """The newest-MAX_ENTRIES boundary applies to the whole logical board, so
    search cannot return an entry that list has already dropped."""
    monkeypatch.setattr(board, "MAX_ENTRIES", 3)
    clock = {"now": datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)}
    monkeypatch.setattr(board, "_now", lambda: clock["now"])
    first, _ = board.claim("b1", "alpha subject", "alpha", ttl_minutes=1)
    clock["now"] += timedelta(minutes=2)
    second, _ = board.claim("b1", "beta subject", "beta", ttl_minutes=1440)
    for index in range(3):
        board.post(f"finding {index}", batch_id="b1", author="beta", kind="finding")
    assert (first["n"], second["n"]) == (1, 2)
    assert [item["n"] for item in board.entries("b1")] == [3, 4, 5]
    assert board.search("b1", "alpha subject") == []
    assert [hit["n"] for hit in board.search("b1", "finding 2")] == [5]
    # occupancy retention is separate from the readable view
    active = board.active_claims("b1")
    assert [(claim["author"], claim["subject"]) for claim in active] == [
        ("beta", "beta subject")
    ]


def test_post_dedup_uses_the_bounded_board_view(monkeypatch):
    """A duplicate outside the retained window is a new entry, not the aged one."""
    monkeypatch.setattr(board, "MAX_ENTRIES", 3)
    first = board.post("alpha note", batch_id="b1", author="alpha")
    claims = [
        board.claim("b1", f"subject {index}", "alpha")[0] for index in range(3)
    ]
    assert [first["n"]] + [entry["n"] for entry in claims] == [1, 2, 3, 4]
    assert [item["n"] for item in board.entries("b1")] == [2, 3, 4]
    again = board.post("alpha note", batch_id="b1", author="alpha")
    assert again["n"] == 5
    assert board.post("alpha note", batch_id="b1", author="alpha")["n"] == 5
