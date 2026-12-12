import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import evaluate_notices, run
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import NoticePredicate, Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.mail_drain import BINDING, NOTICES, VARIANTS
from hermes_upgrade.passes.mail_drain_memory import EXEC, JOBS, QUEUE, ROOT
from hermes_upgrade.passes.registry import notices

CLOCK = datetime(2026, 1, 2, tzinfo=UTC)
DELIVERY_ID = "a" * 32
RECEIPT_DIR = "runtime/bot_live_delivery"


def apply(root, before, after):
    machine = replace(
        Machine.current(),
        sqlite_version=(3, 54, 1),
        managed_file=lambda _: None,
        now=lambda: CLOCK,
        local_zone=UTC,
    )
    registry = Registry(plan.PLANS, plan.PASSES, {"mail-drain": replace(BINDING, machine=machine)}, VARIANTS)
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    outcome = run(
        installation,
        [Migration(before, after, registry.steps(after))],
        reporter=reporter,
        evidence=detect(installation),
    )
    return outcome.owed, [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def park(root, name, sequence, **values):
    path = root / ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "id": name,
        "home": str(root),
        "content": "hello",
        "status": "queued",
        "sequence": sequence,
        "for_failure": True,
        "job": {"id": "j", "execution_id": "e"},
    } | values
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def configure(root):
    (root / "config.yaml").write_text("display: {platforms: {tui: {suppress_warning_notifications: true}}}")
    with closing(sqlite3.connect(root / "state.db")) as db:
        db.execute("CREATE TABLE arbitrary(id TEXT)")


@pytest.mark.parametrize("after", RELEASES[RELEASES.index("0.21.4") :])
@pytest.mark.parametrize(
    "record",
    [
        {},
        {"for_failure": False},
        {"id": ""},
        {"status": "claimed"},
        {"status": "suppressed"},
        {"home": "/absent/home"},
    ],
)
def test_plain_start_keeps_mail(tmp_path, after, record):
    before = RELEASES[RELEASES.index(after) - 1]
    configure(tmp_path)
    path = park(tmp_path, "one.json", 1, **record)
    stamp = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    for _ in range(2):
        assert apply(tmp_path, before, after) == ((), [True])
        assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == stamp
        assert not (tmp_path / QUEUE).exists()


@pytest.mark.parametrize("receipt", ["suppressed", "unknown", "delivered", "failed"])
def test_receipt_does_not_authorize_early_settlement(tmp_path, receipt):
    configure(tmp_path)
    park(tmp_path, "one.json", 1)
    with closing(sqlite3.connect(tmp_path / EXEC, autocommit=True)) as db:
        db.execute(
            "CREATE TABLE executions(id TEXT, job_id TEXT, status TEXT, "
            "delivery_outcome TEXT, claimed_at TEXT)"
        )
        db.execute("INSERT INTO executions VALUES ('e','j','completed','queued','2025-01-01')")
    with closing(sqlite3.connect(tmp_path / QUEUE, autocommit=True)) as db:
        db.execute(
            "CREATE TABLE delivery_tombstones(execution_id TEXT PRIMARY KEY, "
            "terminal_status TEXT CHECK(terminal_status IN ('unknown','suppressed','delivered','failed')), "
            "finished_at TEXT)"
        )
        db.execute("INSERT INTO delivery_tombstones VALUES (?,?,NULL)", ("e", receipt))
        db.execute("CREATE TABLE deliveries (execution_id TEXT PRIMARY KEY, status TEXT, error TEXT)")
        if receipt == "failed":
            db.execute("INSERT INTO deliveries VALUES ('e','failed','synthetic receipt error')")
    (tmp_path / JOBS).write_text(
        json.dumps(
            {
                "jobs": [
                    {"id": "j", "last_status": "delivery_queued", "canonical_completions": ["e"]},
                    {"id": "j", "last_status": "other"},
                ]
            }
        )
    )
    originals = {key: (tmp_path / key).read_bytes() for key in (EXEC, QUEUE, JOBS)}
    assert apply(tmp_path, "0.23.6", "1.0.0") == ((), [True])
    with closing(sqlite3.connect(tmp_path / EXEC)) as db:
        assert db.execute("SELECT status,delivery_outcome FROM executions").fetchone() == (
            "completed",
            "queued",
        )
    outcome = json.loads((tmp_path / JOBS).read_text())
    assert outcome["jobs"][0]["last_status"] == "delivery_queued"
    assert outcome["jobs"][1]["last_status"] == "other"
    assert {key: (tmp_path / key).read_bytes() for key in originals} == originals


def test_mixed_sequence_does_not_change_any_record(tmp_path):
    configure(tmp_path)
    park(tmp_path, "a.json", 1)
    park(tmp_path, "b.json", "two")
    before = snapshot(tmp_path)
    owed, _ = apply(tmp_path, "0.23.6", "1.0.0")
    assert len(owed) == 1 and "J17" in owed[0].message
    assert snapshot(tmp_path) == before


def snapshot(root):
    return {
        p.relative_to(root): (
            p.stat().st_mode,
            p.stat().st_ino,
            p.stat().st_mtime_ns,
            p.read_bytes() if p.is_file() else None,
        )
        for p in root.rglob("*")
        if ".upgrade" not in p.relative_to(root).parts
    }


@pytest.mark.parametrize(
    "before,after,damaged",
    [
        ("0.21.3", "0.21.4", True),
        ("0.22.0", "0.22.2", True),
        ("0.22.2", "0.22.1", False),
    ],
)
def test_empty_object_wedges_only_old_reader(tmp_path, before, after, damaged):
    path = park(tmp_path, "empty.json", 1)
    path.write_text("{}")
    original = snapshot(tmp_path)
    owed, _ = apply(tmp_path, before, after)
    assert len(owed) == int(damaged)
    if damaged:
        assert "J17: cron/bot_chat_pending:" in owed[0].message
    assert snapshot(tmp_path) == original


def test_paused_tick_does_not_consume_pending_record(tmp_path):
    configure(tmp_path)
    path = park(tmp_path, "paused.json", 1)
    (tmp_path / "ESTOP").touch()
    snapshot = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    assert apply(tmp_path, "0.23.6", "1.0.0") == ((), [True])
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == snapshot
    assert not (tmp_path / QUEUE).exists()


def test_registers_both_notices():
    assert set(NOTICES) == {"cron-claimed-delivery", "cron-missing-outcome", "cron-retired-local-fallback"}


@pytest.mark.parametrize(
    "case,reported",
    [
        ("matching", False),
        ("unrelated", True),
        ("mismatched-id", True),
        ("receipt-without-id", False),
        ("unreadable", True),
        ("foreign", True),
        ("missing-sequence", False),
        ("null-sequence", True),
    ],
)
def test_registered_j21_requires_unadmitted_legacy_envelope(tmp_path, case, reported):
    delivery = DELIVERY_ID
    path = park(tmp_path, "witness.json", None if case == "null-sequence" else 8, id=delivery, profile="")
    if case == "missing-sequence":
        record = json.loads(path.read_bytes())
        del record["sequence"]
        path.write_text(json.dumps(record))
    if case in {"matching", "unrelated", "mismatched-id", "receipt-without-id", "unreadable", "foreign"}:
        home = tmp_path / "profiles/other" if case == "foreign" else tmp_path
        key = "b" * 32 if case == "unrelated" else delivery
        receipt = home / RECEIPT_DIR / f"{key}.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_bytes(
            b"\xff"
            if case == "unreadable"
            else json.dumps(
                {
                    **canonical_receipt(home),
                    "delivery_id": "b" * 32 if case == "mismatched-id" else key,
                    **({} if case == "receipt-without-id" else {"id": key}),
                }
            ).encode()
        )
    assert_j21(tmp_path, "1.0.2", reported)


def canonical_receipt(home) -> dict[str, object]:
    # v1.0.2:gateway/session_bot.py:983-984,1009; a new receipt has no `id` alias.
    return {
        "delivery_id": DELIVERY_ID,
        "profile_home": str(home.resolve()),
        "session_id": "bot-chat",
        "principal_id": "cron",
        "message": "hello",
        "status": "queued",
        "admission_id": "admitted-1",
    }


def assert_j21(tmp_path, target, reported):
    initial = snapshot(tmp_path)
    install = discover(tmp_path)
    bound = tuple(n for n in notices(target) if n.id == "cron-retired-local-fallback")
    assert len(bound) == 1
    source = RELEASES[RELEASES.index(target) - 1]
    result = evaluate_notices(install, [Migration(source, target, notices=bound)], evidence=detect(install))
    assert len(result) == int(reported)
    assert snapshot(tmp_path) == initial


def write_j21_case(home, receipt, *, delivery=DELIVERY_ID):
    park(home, "envelope.json", 8, id=delivery, profile="")
    path = home / RECEIPT_DIR / f"{delivery}.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(receipt if isinstance(receipt, bytes) else json.dumps(receipt).encode())
    return path


@pytest.mark.parametrize(
    "status", ["canonical", "queued", "claimed", "settled", "failed", "cancelled", "ambiguous"]
)
def test_j21_admission_is_evidence_at_every_canonical_status(tmp_path, status):
    home = tmp_path / "profiles/own"
    write_j21_case(home, canonical_receipt(home) | {"status": status})
    assert_j21(tmp_path, "1.0.2", False)


@pytest.mark.parametrize(
    "field", ["delivery_id", "profile_home", "session_id", "principal_id", "message", "status"]
)
@pytest.mark.parametrize("damage", ["missing", "wrong-type"])
def test_j21_requires_canonical_receipt_shape(tmp_path, field, damage):
    receipt = canonical_receipt(tmp_path)
    if damage == "missing":
        del receipt[field]
    else:
        receipt[field] = []
    write_j21_case(tmp_path, receipt)
    assert_j21(tmp_path, "1.0.2", True)


@pytest.mark.parametrize(
    "override",
    [
        {"id": "b" * 32},
        {"id": None},
        {"profile_home": ""},
        {"profile_home": "/not-this-home"},
        {"session_id": ""},
        {"principal_id": ""},
        {"status": "delivered"},
        {"admission_id": ""},
        {"admission_id": 1},
    ],
)
def test_j21_rejects_noncanonical_receipt_values(tmp_path, override):
    write_j21_case(tmp_path, canonical_receipt(tmp_path) | override)
    assert_j21(tmp_path, "1.0.2", True)


@pytest.mark.parametrize("target,reported", [("0.22.1", True), ("0.22.3", False), ("1.0.2", False)])
def test_j21_definitive_refusal_requires_target_support(tmp_path, target, reported):
    receipt = canonical_receipt(tmp_path)
    del receipt["admission_id"]
    receipt.update(status="failed", refused=True, reply="", error="refused", reason="agent_blocked")
    write_j21_case(tmp_path, receipt)
    assert_j21(tmp_path, target, reported)


@pytest.mark.parametrize(
    "field,value",
    [
        ("refused", "true"),
        ("refused", 1),
        ("status", "settled"),
        ("status", "ambiguous"),
        ("reply", None),
        ("error", None),
        ("reason", None),
        ("reason", 7),
        ("admission_id", ""),
    ],
)
def test_j21_requires_definitive_refusal_shape(tmp_path, field, value):
    receipt = canonical_receipt(tmp_path)
    del receipt["admission_id"]
    receipt.update(status="failed", refused=True, reply="", error="refused", reason="agent_blocked")
    if value is None:
        del receipt[field]
    else:
        receipt[field] = value
    write_j21_case(tmp_path, receipt)
    assert_j21(tmp_path, "1.0.2", True)


@pytest.mark.parametrize("status", ["settled", "ambiguous"])
def test_j21_bare_terminal_status_is_not_evidence(tmp_path, status):
    receipt = canonical_receipt(tmp_path) | {"status": status}
    del receipt["admission_id"]
    write_j21_case(tmp_path, receipt)
    assert_j21(tmp_path, "1.0.2", True)


@pytest.mark.parametrize("raw", [b"{", b"[]"])
def test_j21_unparseable_or_nonobject_receipt_is_not_evidence(tmp_path, raw):
    write_j21_case(tmp_path, raw)
    assert_j21(tmp_path, "1.0.2", True)


@pytest.mark.parametrize("delivery", ["A" * 32, "a" * 31, "a" * 65])
def test_j21_does_not_probe_invalid_delivery_id(tmp_path, delivery):
    write_j21_case(
        tmp_path, canonical_receipt(tmp_path) | {"delivery_id": delivery, "id": delivery}, delivery=delivery
    )
    assert_j21(tmp_path, "1.0.2", True)


@pytest.mark.parametrize("component", ["runtime", RECEIPT_DIR, f"{RECEIPT_DIR}/{DELIVERY_ID}.json"])
def test_j21_does_not_follow_receipt_links(tmp_path, component):
    write_j21_case(tmp_path, canonical_receipt(tmp_path))
    link = tmp_path / component
    original = tmp_path / "relocated"
    is_dir = link.is_dir()
    link.rename(original)
    try:
        link.symlink_to(original, target_is_directory=is_dir)
    except NotImplementedError, OSError:
        pytest.skip("symlinks unavailable")
    assert_j21(tmp_path, "1.0.2", True)
    assert link.readlink() == original


def test_j21_matches_original_home_when_receipt_is_staged(tmp_path):
    receipt = write_j21_case(tmp_path, canonical_receipt(tmp_path))
    initial = snapshot(tmp_path)
    install = discover(tmp_path)
    bound = tuple(n for n in notices("1.0.2") if n.id == "cron-retired-local-fallback")
    assert len(bound) == 1

    def stage_receipt(ctx):
        staged = ctx.home.writable(receipt.relative_to(tmp_path).as_posix())
        assert staged != receipt and staged.read_bytes() == receipt.read_bytes()

    step = Step("stage-receipt", "Stage an identical receipt", "root", lambda _: True, stage_receipt)
    result = run(
        install, [Migration("1.0.1", "1.0.2", (step,), notices=bound)],
        reporter=Mock(spec=Reporter), evidence=detect(install),
    )
    assert not result.owed
    assert snapshot(tmp_path) == initial


@pytest.mark.parametrize("before,after,damaged", [("0.21.3", "0.21.4", True), ("0.21.5", "0.21.6", False)])
def test_bom_uses_tagged_reader(tmp_path, before, after, damaged):
    # v2026.9.21:cron/bot_chat_delivery.py:39-55; v0.21.6 reads utf-8-sig.
    path = park(tmp_path, "bom.json", 1)
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    original = snapshot(tmp_path)
    owed, _ = apply(tmp_path, before, after)
    assert len(owed) == int(damaged)
    if damaged:
        assert "J17" in owed[0].message
    assert snapshot(tmp_path) == original


@pytest.mark.parametrize("before,after,damaged", [("0.22.0", "0.22.2", True), ("0.22.2", "0.22.1", False)])
def test_old_reader_sorts_nonqueued_before_filtering(tmp_path, before, after, damaged):
    # v0.22.2:cron/bot_chat_delivery.py:39-55,97-107; v0.22.1:cron/bot_chat_legacy.py:35-49.
    park(tmp_path, "queued.json", 1)
    park(tmp_path, "claimed.json", "two", status="claimed")
    original = snapshot(tmp_path)
    owed, _ = apply(tmp_path, before, after)
    assert len(owed) == int(damaged)
    if damaged:
        assert "J17" in owed[0].message
    assert snapshot(tmp_path) == original


def test_retirement_notice_includes_own_profile(tmp_path):
    from hermes_upgrade.passes.mail_drain import retired_local_fallback

    # v0.22.2:cron/bot_chat_delivery.py:75-82,129-138 stores the empty profile verbatim.
    candidates = [park(tmp_path, "own.json", 1, profile=""), park(tmp_path, "other.json", 2, profile="other")]
    park(tmp_path, "not-legacy.json", 3, profile=None)
    inst = discover(tmp_path)
    original = snapshot(tmp_path)
    for candidate in candidates:

        def selected(ctx, name=candidate.name):
            return (key for key in retired_local_fallback(ctx) if key.endswith("/" + name))

        notice = NoticePredicate(entries=selected).bind(
            "cron-retired-local-fallback",
            plan.PASSES["mail-drain"].scope,
            "(a)",
            "An older queued Bot Chat result now waits for a live owner of its chat. "
            "The former local fallback sender is no longer available.",
        )
        result = evaluate_notices(
            inst, [Migration("0.22.2", "0.22.1", (), notices=(notice,))], evidence=detect(inst)
        )
        assert len(result) == 1
    assert snapshot(tmp_path) == original


@pytest.mark.parametrize(
    "status,receipt,count",
    [
        ("claimed", "delivered", 0),
        ("claimed", "unknown", 1),
        ("transferred", "pending", 1),
        ("transferred", "suppressed", 0),
        ("transferred", "missing", 1),
    ],
)
def test_catalogue_evaluates_j09_and_j16(tmp_path, status, receipt, count):
    park(tmp_path, "witness.json", 1, status=status)
    with closing(sqlite3.connect(tmp_path / EXEC, autocommit=True)) as db:
        db.execute("CREATE TABLE executions(id TEXT, delivery_outcome TEXT)")
        db.execute("INSERT INTO executions VALUES ('e','queued')")
    with closing(sqlite3.connect(tmp_path / QUEUE, autocommit=True)) as db:
        db.execute("CREATE TABLE deliveries(execution_id TEXT,status TEXT,error TEXT)")
        db.execute("CREATE TABLE delivery_tombstones(execution_id TEXT,terminal_status TEXT)")
        if receipt not in {"missing", "suppressed"}:
            db.execute("INSERT INTO deliveries VALUES ('e',?,NULL)", (receipt,))
        elif receipt == "suppressed":
            db.execute("INSERT INTO delivery_tombstones VALUES ('e','suppressed')")
    notices = tuple(
        predicate.bind(key, plan.PASSES["mail-drain"].scope, row[4], row[5])
        for key, predicate in NOTICES.items()
        if key != "cron-retired-local-fallback"
        if (row := plan.NOTICES[key])
    )
    inst = discover(tmp_path)
    result = evaluate_notices(
        inst, [Migration("0.23.6", "1.0.0", (), notices=notices)], evidence=detect(inst)
    )
    assert len(result) == count
    if count:
        key = "cron-claimed-delivery" if status == "claimed" else "cron-missing-outcome"
        assert result[0].message == plan.NOTICES[key][-1]
