"""Tests for the shared delegation board (agent/delegation_board.py)."""

from __future__ import annotations

import builtins
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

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


def test_claim_receipt_observes_only_claims_already_recorded(monkeypatch):
    """The receipt is the register state as this claim writes it, taken under the
    board lock; a sibling that claims in the next moment is not in it, and that
    sibling's own receipt names this claim (advisory, serialized, not mutual)."""
    board.claim("b1", "task", "alpha", ttl_minutes=60)
    real_active = board.active_claims
    fired: list[bool] = []

    def late_sibling(*args, **kwargs):
        # Simulate a sibling claiming in the window after this claim's write.
        if not fired:
            fired.append(True)
            board.claim("b1", "task", "gamma", ttl_minutes=60)
        return real_active(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(board, "active_claims", late_sibling)
        _, conflicts = board.claim("b1", "task", "beta", ttl_minutes=60)
    assert [claim["author"] for claim in conflicts] == ["alpha"]
    assert [claim["author"] for claim in board.active_claims("b1")] == ["alpha", "beta"]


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


def test_an_unreadable_claim_register_fails_the_claim_instead_of_clearing_it(monkeypatch):
    """Only genuine absence means empty. An existing register that cannot be read
    must fail the operation explicitly, preserving the live leases it could not see."""
    board.claim("b1", "task", "alpha", ttl_minutes=1440)
    register = board._claims_path("b1")
    real_open = builtins.open

    def deny_register_read(path, *args, **kwargs):
        if Path(path) == register and (not args or args[0] == "r"):
            raise PermissionError(13, "Permission denied", str(path))
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", deny_register_read)
        with pytest.raises(ValueError, match="unreadable"):
            board.claim("b1", "task", "beta")
        with pytest.raises(ValueError, match="unreadable"):
            board.active_claims("b1")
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


def _legacy_claim_line(lease: dict) -> dict:
    """The JSONL claim entry older boards wrote next to the register row."""
    return {
        "n": lease["n"],
        "ts": lease["ts"],
        "author": lease["author"],
        "kind": "claim",
        "text": lease["subject"],
        "ttl_minutes": lease["ttl_minutes"],
    }


def _append_board_entry(entry: dict) -> None:
    path = board.board_path("b1")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def test_list_and_search_take_one_snapshot_across_board_and_claim_register(monkeypatch):
    """A sibling's post+claim cannot land between the JSONL read and the
    register read: the reader holds the board lock across both, so it returns a
    legal snapshot (G1) rather than G1/G3."""
    import threading

    first = board.post("alpha note", batch_id="b1", author="alpha")
    assert first["n"] == 1
    real_read = board._read
    reader_at_board = threading.Event()
    release_reader = threading.Event()
    seen = {"board_read": False}

    def paced_read(path):
        result = real_read(path)
        if path == board.board_path("b1") and not seen["board_read"]:
            seen["board_read"] = True
            reader_at_board.set()
            release_reader.wait(timeout=5)
        return result

    monkeypatch.setattr(board, "_read", paced_read)
    results = {}
    reader = threading.Thread(target=lambda: results.update(listed=board.entries("b1")))
    reader.start()
    assert reader_at_board.wait(timeout=5)
    sibling_done = threading.Event()

    def sibling():
        posted = board.post("beta note", batch_id="b1", author="beta")
        claimed, _ = board.claim("b1", "beta subject", "beta")
        results["sibling"] = (posted["n"], claimed["n"])
        sibling_done.set()

    writer = threading.Thread(target=sibling)
    writer.start()
    try:
        assert not sibling_done.wait(timeout=1.0)
    finally:
        release_reader.set()
        reader.join(timeout=5)
        writer.join(timeout=5)
    assert results["sibling"] == (2, 3)
    assert [item["n"] for item in results["listed"]] == [1]
    assert [item["n"] for item in board.entries("b1")] == [1, 2, 3]


def test_a_matching_legacy_claim_mirror_is_admitted_once():
    """A legacy JSONL claim line that mirrors its register row (same number,
    author, text, timestamp and ttl) reads as one entry and the next number is
    allocated past it."""
    entry, _ = board.claim("b1", "alpha subject", "alpha", ttl_minutes=60)
    register = json.loads(board._claims_path("b1").read_text(encoding="utf-8"))
    _append_board_entry(_legacy_claim_line(register["history"][0]))
    listed = board.entries("b1")
    assert [(item["n"], item["kind"], item["text"]) for item in listed] == [
        (entry["n"], "claim", "alpha subject"),
    ]
    assert [hit["n"] for hit in board.search("b1", "alpha subject")] == [entry["n"]]
    note = board.post("follow-up", batch_id="b1", author="beta")
    assert note["n"] == 2
    assert [item["n"] for item in board.entries("b1")] == [1, 2]


def _contradictory_board_store(shape: str) -> tuple[str, str]:
    """Register plus JSONL whose overlapping numbers name different records."""
    register_path = board._claims_path("b1")
    board_path = board.board_path("b1")
    entry, _ = board.claim("b1", "alpha subject", "alpha", ttl_minutes=1440)
    register_raw = register_path.read_text(encoding="utf-8")
    lease = json.loads(register_raw)["history"][0]
    mirror = _legacy_claim_line(lease)
    note = {
        "n": entry["n"],
        "ts": lease["ts"],
        "author": "beta",
        "kind": "note",
        "text": "clashing note",
    }
    duplicate = {
        "n": 90,
        "ts": lease["ts"],
        "author": "beta",
        "kind": "note",
        "text": "duplicate number",
    }
    rows = {
        "note_number_collision": [note],
        "claim_disagrees": [dict(mirror, text="different subject")],
        "claim_author_disagrees": [dict(mirror, author="beta")],
        "claim_ttl_disagrees": [dict(mirror, ttl_minutes=5)],
        "duplicate_board_number": [duplicate, duplicate],
    }[shape]
    for row in rows:
        _append_board_entry(row)
    return register_raw, board_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "shape",
    [
        "note_number_collision",
        "claim_disagrees",
        "claim_author_disagrees",
        "claim_ttl_disagrees",
        "duplicate_board_number",
    ],
)
def test_a_contradictory_board_and_register_overlap_fails_closed(shape):
    """Contradictory numbers across the JSONL file and the claim register are
    rejected by list/search/post/claim without rewriting either store."""
    register_path = board._claims_path("b1")
    board_path = board.board_path("b1")
    register_raw, board_raw = _contradictory_board_store(shape)
    with pytest.raises(ValueError, match="malformed"):
        board.entries("b1")
    with pytest.raises(ValueError, match="malformed"):
        board.search("b1", "alpha")
    with pytest.raises(ValueError, match="malformed"):
        board.post("new note", batch_id="b1", author="gamma")
    with pytest.raises(ValueError, match="malformed"):
        board.claim("b1", "new subject", "gamma", ttl_minutes=1440)
    assert register_path.read_text(encoding="utf-8") == register_raw
    assert board_path.read_text(encoding="utf-8") == board_raw


def _aged_out_live_claim() -> tuple[str, dict]:
    """Cap 3: live claims G1-G4, history G2-G4, so G1 stays live while its
    record aged out of the bounded history window."""
    first, _ = board.claim("b1", "alpha subject", "alpha", ttl_minutes=1440)
    assert first["n"] == 1
    for subject in ("one", "two", "three"):
        board.claim("b1", subject, "beta", ttl_minutes=1440)
    register_raw = board._claims_path("b1").read_text(encoding="utf-8")
    register = json.loads(register_raw)
    assert [record["n"] for record in register["claims"]] == [1, 2, 3, 4]
    assert [record["n"] for record in register["history"]] == [2, 3, 4]
    return register_raw, register["claims"][0]


@pytest.mark.parametrize("shape", ["note_number_collision", "claim_disagrees"])
def test_an_aged_out_live_claim_still_owns_its_board_number(monkeypatch, shape):
    """The identity lookup is the union of live occupancy and claim history: a
    live lease the full window evicted still rejects a contradictory JSONL
    entry under its G number without widening the visible window."""
    monkeypatch.setattr(board, "MAX_ENTRIES", 3)
    register_raw, lease = _aged_out_live_claim()
    mirror = _legacy_claim_line(lease)
    clash = {
        "note_number_collision": {
            "n": lease["n"],
            "ts": lease["ts"],
            "author": "beta",
            "kind": "note",
            "text": "clashing note",
        },
        "claim_disagrees": dict(mirror, text="different subject"),
    }[shape]
    _append_board_entry(clash)
    board_raw = board.board_path("b1").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="malformed"):
        board.entries("b1")
    with pytest.raises(ValueError, match="malformed"):
        board.search("b1", "clash")
    with pytest.raises(ValueError, match="malformed"):
        board.post("new note", batch_id="b1", author="gamma")
    with pytest.raises(ValueError, match="malformed"):
        board.claim("b1", "new subject", "gamma", ttl_minutes=1440)
    assert board._claims_path("b1").read_text(encoding="utf-8") == register_raw
    assert board.board_path("b1").read_text(encoding="utf-8") == board_raw


def test_a_matching_legacy_mirror_of_an_aged_out_live_claim_is_admitted_once(
    monkeypatch,
):
    monkeypatch.setattr(board, "MAX_ENTRIES", 3)
    _register_raw, lease = _aged_out_live_claim()
    _append_board_entry(_legacy_claim_line(lease))
    assert [item["n"] for item in board.entries("b1")] == [2, 3, 4]
    assert board.post("follow-up", batch_id="b1", author="gamma")["n"] == 5
    assert any(
        claim["author"] == "alpha" and claim["subject"] == "alpha subject"
        for claim in board.active_claims("b1")
    )


def test_an_aged_out_live_claim_still_owns_its_board_number_at_the_default_cap():
    """Default MAX_ENTRIES=1000: live G1 aged out of the full history window
    (G2-G1001) still rejects a contradictory JSONL note at G1."""
    ts = "2026-01-01T00:00:00+00:00"

    def lease(n: int) -> dict:
        return {
            "n": n,
            "author": "alpha",
            "subject": f"subject {n}",
            "ts": ts,
            "ttl_minutes": 1440,
        }

    register = {
        "claims": [lease(1), lease(1001)],
        "history": [lease(n) for n in range(2, 1002)],
    }
    register_path = board._claims_path("b1")
    register_path.parent.mkdir(parents=True, exist_ok=True)
    register_path.write_text(json.dumps(register), encoding="utf-8")
    _append_board_entry(
        {"n": 1, "ts": ts, "author": "beta", "kind": "note", "text": "clashing note"}
    )
    with pytest.raises(ValueError, match="malformed"):
        board.entries("b1")
    with pytest.raises(ValueError, match="malformed"):
        board.search("b1", "clashing")
    with pytest.raises(ValueError, match="malformed"):
        board.post("new note", batch_id="b1", author="gamma")
    with pytest.raises(ValueError, match="malformed"):
        board.claim("b1", "new subject", "gamma", ttl_minutes=1440)
