"""Canonical delivery invariants: stable envelope IDs, authority-only admission,
immutable receipts. The mailbox is receipt storage, never an execution queue."""
import json
import os
import sys
from pathlib import Path

import pytest

from bots import live_delivery as mailbox


class _FakeAuthority:
    """Stands in for the profile authority's ``bot_relay.deliver`` RPC."""

    def __init__(self):
        self.calls = []
        self.records = {}

    def __call__(self, home, params):
        self.calls.append((Path(home).resolve(), dict(params)))
        record = self.records.get(params["id"])
        if record is None:
            record = self.records[params["id"]] = dict(
                status="queued", delivery_id=params["id"], profile_home=str(Path(home).resolve()),
                session_id="local-bot", message=params["message"], admission_id="adm-" + params["id"][:6],
                reply="", **({"author": params["author"]} if "author" in params else {}))
            with mailbox._locked(home) as root:
                mailbox._write(root / f"{params['id']}.json", record)
        return {k: record[k] for k in ("status", "delivery_id", "profile_home", "session_id", "reply")}


def _owner(home):
    return dict(profile_home=str(Path(home).resolve()), session_id="local-bot",
                lease_id="authority-1", live_session_id="local-bot")


def test_same_envelope_id_admits_once(tmp_path, monkeypatch):
    authority = _FakeAuthority()
    monkeypatch.setattr(mailbox, "authority_delivery", authority)
    delivery_id = "a" * 32
    queued = mailbox.deliver_to_live_owner(tmp_path, _owner(tmp_path), "héllo 世界", delivery_id=delivery_id)
    assert queued["status"] == "queued" and queued["delivery_id"] == delivery_id
    # Receipts are written as plain UTF-8 and read back BOM-tolerantly (main 61dc26cd7d9).
    path = tmp_path / "runtime" / mailbox.DELIVERY_DIR_NAME / f"{delivery_id}.json"
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    path.write_bytes(b"\xef\xbb\xbf" + raw)
    # Exact retry inspects the same admission; it never mints a second envelope.
    assert mailbox.deliver_to_live_owner(tmp_path, _owner(tmp_path), "héllo 世界", delivery_id=delivery_id) == queued
    assert [params["id"] for _home, params in authority.calls] == [delivery_id, delivery_id]
    assert len(authority.records) == 1
    # Reading the receipt resolves through the same admission, not a local guess.
    assert mailbox.read_delivery_result(tmp_path, delivery_id)["status"] == "queued"
    if os.name != "nt":
        for path in (tmp_path / "runtime" / mailbox.DELIVERY_DIR_NAME).iterdir():
            assert path.stat().st_mode & 0o077 == 0


def test_mailbox_lock_continues_when_directory_hardening_is_denied(tmp_path, monkeypatch, caplog):
    """An inherited Windows ACL may deny chmod without making the mailbox unusable."""
    real_chmod = Path.chmod

    def deny_mailbox_chmod(path, mode, *, follow_symlinks=True):
        if path == tmp_path / "runtime" / mailbox.DELIVERY_DIR_NAME:
            raise PermissionError("[WinError 5] Access is denied")
        return real_chmod(path, mode, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "chmod", deny_mailbox_chmod)
    with mailbox._locked(tmp_path) as root:
        assert root == tmp_path / "runtime" / mailbox.DELIVERY_DIR_NAME
    assert "could not harden mailbox directory" in caplog.text


def test_cancel_queued_delivery_cancels_only_an_unadmitted_receipt(tmp_path, monkeypatch):
    """main's cancel fence on the owner seam: a legacy unadmitted queued receipt is cancelled
    once (idempotent); an authority admission is never cancelled from the mailbox."""
    key = "3" * 32
    with mailbox._locked(tmp_path) as root:
        mailbox._write(root / f"{key}.json", dict(
            delivery_id=key, id=key, status="queued", message="first", created_at=1, sequence=1,
            owner=_owner(tmp_path), **_owner(tmp_path)))
    cancelled = mailbox.cancel_queued_delivery(tmp_path, key, error="owner closed", reason="runtime_offline")
    assert cancelled["status"] == "cancelled" and cancelled["error"] == "owner closed"
    assert mailbox.cancel_queued_delivery(tmp_path, key, error="again", reason="runtime_offline") == cancelled

    authority = _FakeAuthority()
    monkeypatch.setattr(mailbox, "authority_delivery", authority)
    admitted = mailbox.deliver_to_live_owner(tmp_path, _owner(tmp_path), "second", delivery_id="4" * 32)
    kept = mailbox.cancel_queued_delivery(tmp_path, admitted["delivery_id"], error="x", reason="runtime_offline")
    assert kept["status"] != "cancelled"
    assert mailbox.read_delivery_result(tmp_path, admitted["delivery_id"])["status"] == "queued"


@pytest.mark.parametrize("intent_state", ["new", "existing", "raced"])
def test_live_dm_bom_readers_preserve_pinned_intent(tmp_path, monkeypatch, intent_state):
    """Main 61dc26cd7d9 on the canonical door: a BOM-prefixed DM payload and a BOM-prefixed pinned
    intent read back intact, a pinned intent is never replaced by a rewritten payload, and a
    damaged intent retains its evidence instead of retrying a transport."""
    import hermes_cli.gateway_runtime as runtime
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    from bots import dm_delivery as bot_mode_dm

    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "chat", "cli", title="Bot Chat")
    monkeypatch.setattr(runtime, "discover_gateway_endpoint", _ready("authority-1"))
    authority = _FakeAuthority()
    monkeypatch.setattr(mailbox, "authority_delivery", authority)
    try:
        owner = mailbox.find_canonical_live_owner(tmp_path)
        assert owner is not None
        payload = tmp_path / "message.txt"
        payload.write_bytes("héllo 世界".encode("utf-8-sig"))
        intent_path = Path(str(payload) + ".live.json")
        author = {"id": "bot:coder", "name": "Renée", "is_bot": True}
        intent = dict(owner=owner, message="pinned 世界", delivery_id="d" * 32, author=author)
        encoded = json.dumps(intent, ensure_ascii=False).encode("utf-8-sig")
        if intent_state == "existing":
            intent_path.write_bytes(encoded)
        elif intent_state == "raced":
            real_open = os.open

            def competing_intent(path, flags, *args, **kwargs):
                if Path(path) == intent_path:
                    intent_path.write_bytes(encoded)
                return real_open(path, flags, *args, **kwargs)

            monkeypatch.setattr(os, "open", competing_intent)
        record = bot_mode_dm._admit_live_dm(tmp_path, str(payload), author)
        assert record is not None and record["status"] == "queued"
        admitted = authority.records[record["delivery_id"]]
        assert admitted["message"] == ("héllo 世界" if intent_state == "new" else "pinned 世界")
        assert admitted["author"] == author
        if intent_state == "new":
            assert not intent_path.read_bytes().startswith(b"\xef\xbb\xbf")
            intent_path.write_bytes(b"\xef\xbb\xbf" + intent_path.read_bytes())
        payload.write_text("must not replace pinned payload", encoding="utf-8")
        assert bot_mode_dm._admit_live_dm(None, str(payload)) == record
        assert len(authority.records) == 1
        intent_path.write_bytes(b"\xef\xbb\xbf{broken")
        assert bot_mode_dm._run_delivery([], str(payload), stdin_file=False, profile_home=tmp_path) == 1
        assert payload.exists()  # Ambiguous admission must retain its evidence, not retry a transport.
    finally:
        db.close()


def test_owner_from_another_home_or_malformed_id_is_refused_before_admission(tmp_path, monkeypatch):
    authority = _FakeAuthority()
    monkeypatch.setattr(mailbox, "authority_delivery", authority)
    foreign = dict(_owner(tmp_path), profile_home=str(tmp_path / "elsewhere"))
    with pytest.raises(ValueError, match="different profile home"):
        mailbox.deliver_to_live_owner(tmp_path, foreign, "hello", delivery_id="b" * 32)
    with pytest.raises(ValueError, match="delivery id"):
        mailbox.deliver_to_live_owner(tmp_path, _owner(tmp_path), "hello", delivery_id="../evil")
    assert authority.calls == []


def test_receipt_read_retains_the_immutable_author_without_replaying_admission(tmp_path, monkeypatch):
    """The owner-published local projection keeps the author; polling never replays admission."""
    authority = _FakeAuthority()
    monkeypatch.setattr(mailbox, "authority_delivery", authority)
    delivery_id = "d" * 32
    author = {"kind": "user", "id": "u-1", "display": "Ann"}
    queued = mailbox.deliver_to_live_owner(tmp_path, _owner(tmp_path), "hello", delivery_id=delivery_id, author=author)
    polled = mailbox.read_delivery_result(tmp_path, delivery_id)
    assert all(polled[key] == value for key, value in queued.items())
    assert polled['author'] == author
    assert [params.get("author") for _home, params in authority.calls] == [author]


def _ready(instance_id):
    from types import SimpleNamespace

    return lambda home, timeout: SimpleNamespace(state="ready", endpoint=SimpleNamespace(instance_id=instance_id))


def test_canonical_owner_is_the_authority_and_follows_compression(tmp_path, monkeypatch):
    import hermes_cli.gateway_runtime as runtime
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    from types import SimpleNamespace

    monkeypatch.setattr(runtime, "discover_gateway_endpoint",
                        lambda home, timeout: SimpleNamespace(state="absent", endpoint=None))
    with pytest.raises(ValueError, match="authority"):
        mailbox.find_canonical_live_owner(tmp_path)

    monkeypatch.setattr(runtime, "discover_gateway_endpoint", _ready("authority-1"))
    assert mailbox.find_canonical_live_owner(tmp_path) is None  # no state.db yet
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "scratch", "cli", title="Scratch")
        # No Bot Chat yet is still a deliverable owner: the authority creates the chat on
        # first delivery (create-if-missing), so discovery reports an empty tip, not None.
        assert mailbox.find_canonical_live_owner(tmp_path)["session_id"] == ""
        seed_session(db, "chat", "cli", title="Bot Chat")
        owner = mailbox.find_canonical_live_owner(tmp_path)
        assert owner["canonical"] is True and owner["lease_id"] == "authority-1"
        assert owner["session_id"] == owner["live_session_id"] == "chat"
        db.sessions.end("chat", "compression")
        seed_session(db, "tip", "cli", parent_session_id="chat")
        assert mailbox.find_canonical_live_owner(tmp_path)["session_id"] == "tip"
    finally:
        db.close()


def test_delivery_forwards_the_sender(tmp_path, monkeypatch):
    from bots import live_delivery as mailbox

    authority = _FakeAuthority()
    monkeypatch.setattr(mailbox, "authority_delivery", authority)
    owner = dict(profile_home=str(tmp_path.resolve()), session_id="chat", lease_id="lease", live_session_id="live")
    author = {"id": "bot:coder", "name": "coder", "is_bot": True}
    queued = mailbox.deliver_to_live_owner(tmp_path, owner, "hello", delivery_id="b" * 32, author=author)
    assert authority.calls[-1][1]["author"] == author
    assert authority.records["b" * 32]["author"] == author
    assert mailbox.deliver_to_live_owner(tmp_path, owner, "hello", delivery_id="b" * 32, author=author) == queued
    mailbox.deliver_to_live_owner(tmp_path, owner, "no sender", delivery_id="c" * 32)
    assert "author" not in authority.calls[-1][1]


def test_non_dict_ticket_fails_exact_id_reads_closed(tmp_path):
    """Malformed is not absent: an exact-id receipt read raises instead of reporting "no record"."""
    from bots import live_delivery as mailbox

    bad = tmp_path / "runtime" / mailbox.DELIVERY_DIR_NAME / f"{'e' * 32}.json"
    bad.parent.mkdir(parents=True)
    bad.write_text('"oops"', encoding="utf-8")  # parses, but is not a record
    with pytest.raises(ValueError):
        mailbox.read_delivery_result(tmp_path, "e" * 32)
    assert bad.read_text(encoding="utf-8") == '"oops"'


def test_receipt_wait_polls_the_local_receipt_and_outlives_an_unreachable_owner(tmp_path, monkeypatch):
    """A sender's wait reads the receipt file the owner republishes; it never dials the authority
    (one fresh websocket per 0.5 s tick for up to 30 min) and an owner restart mid-wait is just a
    longer pending stretch, not an exception that abandons the reply."""
    import threading

    dials = []

    def unreachable(home, params):
        dials.append(params["id"])
        raise ValueError("profile authority is not ready")

    monkeypatch.setattr(mailbox, "authority_delivery", unreachable)
    monkeypatch.setattr(mailbox, "_POLL_SECONDS", 0.01)
    key = "f" * 32
    admitted = dict(delivery_id=key, profile_home=str(tmp_path.resolve()), session_id="bot", principal_id="owner",
                    message="hello", admission_id="adm-1", status="canonical")
    with mailbox._locked(tmp_path) as root:
        mailbox._write(root / f"{key}.json", admitted)
    pending = mailbox.await_delivery(tmp_path, key, 0.05)
    assert pending["status"] == "queued", pending  # admitted, outcome not yet published

    def publish():
        with mailbox._locked(tmp_path) as root:
            mailbox._write(root / f"{key}.json", dict(admitted, status="settled", reply="PONG"))
    threading.Timer(0.1, publish).start()
    settled = mailbox.await_delivery(tmp_path, key, 5)
    assert (settled["status"], settled["reply"]) == ("settled", "PONG")
    assert dials == []


@pytest.mark.platforms("linux", "macos")
def test_mailbox_lock_refuses_a_dir_another_uid_owns_when_chmod_is_denied(tmp_path, monkeypatch):
    """On POSIX chmod fails only for a dir this uid doesn't own: that mailbox is refused, not used."""
    root = tmp_path / "runtime" / mailbox.DELIVERY_DIR_NAME
    root.mkdir(parents=True)
    real_chmod = Path.chmod

    def deny(target, mode, *, follow_symlinks=True):
        if Path(target) == root:
            raise PermissionError(1, "Operation not permitted", str(target))
        return real_chmod(target, mode, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "chmod", deny)
    monkeypatch.setattr(os, "getuid", lambda: root.stat().st_uid + 1)
    with pytest.raises(PermissionError):
        with mailbox._locked(tmp_path):
            pass


@pytest.mark.asyncio
async def test_legacy_gateway_rejecting_only_notice_gets_same_delivery_without_presentation(caplog):
    from unittest.mock import AsyncMock, call
    from hermes_cli.gateway_client import rpc_error

    params = dict(id="a" * 64, profile="default", session_id="bot", message="job result",
                  notification_category="diagnostic")
    refusal = rpc_error({"code": 4001, "message": "invalid_params",
                         "data": {"reason": "invalid_params", "fields": ["presentation"]}})
    client = AsyncMock()
    receipt = {"status": "queued", "delivery_id": params["id"]}
    client.rpc.side_effect = [refusal, receipt]
    notice = dict(params, presentation="notice")
    assert await mailbox._call_authority(client, "bot_relay.deliver", notice) == receipt
    assert client.rpc.await_args_list == [call("bot_relay.deliver", **notice), call("bot_relay.deliver", **params)]
    assert notice["presentation"] == "notice"
    assert "gateway" in caplog.text and params["message"] not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("method,extra,fields", [
    ("bot_relay.deliver", {}, None),  # operator refusal
    ("bot_relay.deliver", {}, ["presentation", "message"]),
    ("bot_relay.deliver", {"author": {"id": "peer"}}, ["presentation"]),
    ("bot_relay.settle", {}, ["presentation"]),
])
async def test_notice_fallback_never_replays_other_refusals(method, extra, fields):
    from unittest.mock import AsyncMock
    from hermes_cli.gateway_client import GatewayRPCError

    client = AsyncMock()
    client.rpc.side_effect = GatewayRPCError("invalid_params", 4001, {"fields": fields})
    with pytest.raises(GatewayRPCError):
        await mailbox._call_authority(client, method, dict(presentation="notice", **extra))
    client.rpc.assert_awaited_once()


@pytest.mark.asyncio
async def test_notice_transport_timeout_is_not_retried():
    from unittest.mock import AsyncMock

    client = AsyncMock()
    client.rpc.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        await mailbox._call_authority(client, "bot_relay.deliver", {"presentation": "notice"})
    client.rpc.assert_awaited_once()


def test_authority_delivery_dials_from_a_thread_with_a_running_loop(tmp_path, monkeypatch):
    """A gateway-hosted message_agent call runs on a thread that already has a running loop;
    the authority request must still execute rather than die in asyncio.run() before dialing."""
    import asyncio
    from types import SimpleNamespace

    from hermes_cli import gateway_runtime

    probed = []

    def discover(home, timeout):
        probed.append(Path(home))
        return SimpleNamespace(state="stopped", endpoint=None)

    monkeypatch.setattr(gateway_runtime, "discover_gateway_endpoint", discover)

    async def tool_call_on_loop():
        return mailbox.authority_delivery(tmp_path, {"id": "0" * 64, "message": "probe"})

    with pytest.raises(mailbox.PreDialError, match="profile authority is not ready"):
        asyncio.run(tool_call_on_loop())
    assert probed == [tmp_path.resolve()]


def _spy_dm_files(bot_mode_dm, monkeypatch):
    dm_files = []
    real_write = bot_mode_dm._write_dm_file

    def spy_write(content):
        path = real_write(content)
        dm_files.append(path)
        return path

    monkeypatch.setattr(bot_mode_dm, "_write_dm_file", spy_write)
    return dm_files


def test_pre_dial_failure_is_a_definite_no_send_not_ambiguous(tmp_path, monkeypatch):
    """#139303: a dial that dies before ``bot_relay.deliver`` reached the socket admits
    nothing — the pinned intent is dropped and the sender hears 'safe to resend',
    instead of the old 'ambiguous / do not resend' that stranded the DM."""
    from bots import live_delivery as live
    from bots import dm_delivery as bot_mode_dm

    def refused(home, params):
        raise live.PreDialError("dial refused before the RPC went out")

    monkeypatch.setattr(live, "find_canonical_live_owner", lambda home: _owner(tmp_path))
    monkeypatch.setattr(live, "authority_delivery", refused)
    dm_files = _spy_dm_files(bot_mode_dm, monkeypatch)

    payload = json.loads(bot_mode_dm._start_delivery(
        ["hermes", "-p", "researcher"], "hello", "@researcher",
        stdin_file=False, task_id=None, agent=None, profile_home=tmp_path))

    assert payload["reason"] == "runtime_unavailable"
    assert "safe to resend" in payload["error"]
    assert "Do not resend" not in payload["error"]
    dm_file = Path(dm_files[0])
    assert not dm_file.exists()  # nothing was admitted: no evidence to retain
    assert not Path(str(dm_file) + ".live.json").exists()  # the pinned intent can never settle


def test_pre_dial_failure_on_a_retried_intent_stays_ambiguous(tmp_path, monkeypatch):
    """An intent pinned by an earlier attempt may already be admitted: a later pre-dial death
    proves nothing about that attempt, so the outcome stays unknown and the evidence is kept."""
    from bots import live_delivery as live
    from bots import dm_delivery as bot_mode_dm

    def refused(home, params):
        raise live.PreDialError("dial refused before the RPC went out")

    dm_file = bot_mode_dm._write_dm_file("hello")
    intent = Path(bot_mode_dm._live_intent_file(dm_file))
    intent.write_text(json.dumps(dict(owner=_owner(tmp_path), message="hello",
                                      delivery_id=bot_mode_dm._dm_delivery_id(dm_file))), encoding="utf-8")
    monkeypatch.setattr(live, "authority_delivery", refused)

    with pytest.raises(live.PreDialError):
        bot_mode_dm._admit_live_dm(None, dm_file)
    assert intent.exists() and Path(dm_file).exists()


CORRUPT_PINNED_INTENTS = [b"{bad", b"", b"\xff\xfe", b"[]", b"null", b"12"]


def _without(home, *keys):
    return {key: value for key, value in _owner(home).items() if key not in keys}


# Every shape ``_admit_live_dm`` and the owner door read back: a pin missing any of it can
# neither admit nor stand as the evidence of the attempt that admitted.
NOT_PINS = {
    "empty-object": lambda home: {},
    "owner-is-not-an-object": lambda home: dict(owner="local", message="hi", delivery_id="a" * 64),
    "owner-is-empty": lambda home: dict(owner={}, message="hi", delivery_id="a" * 64),
    "owner-without-profile-home": lambda home: dict(owner=_without(home, "profile_home"),
                                                    message="hi", delivery_id="a" * 64),
    "profile-home-is-not-a-string": lambda home: dict(owner=dict(_owner(home), profile_home=7),
                                                      message="hi", delivery_id="a" * 64),
    "profile-home-is-empty": lambda home: dict(owner=dict(_owner(home), profile_home=""),
                                               message="hi", delivery_id="a" * 64),
    "owner-without-a-lease": lambda home: dict(owner=_without(home, "lease_id"),
                                               message="hi", delivery_id="a" * 64),
    "owner-without-a-live-session": lambda home: dict(owner=_without(home, "live_session_id"),
                                                      message="hi", delivery_id="a" * 64),
    "message-is-not-a-string": lambda home: dict(owner=_owner(home), message=None, delivery_id="a" * 64),
    "message-missing": lambda home: dict(owner=_owner(home), delivery_id="a" * 64),
    "delivery-id-is-not-a-string": lambda home: dict(owner=_owner(home), message="hi", delivery_id=7),
    "delivery-id-missing": lambda home: dict(owner=_owner(home), message="hi"),
}


def _pin(dm_file, payload):
    """Pin a live intent beside a DM file exactly as an earlier attempt would have."""
    from bots import dm_delivery as bot_mode_dm

    intent = Path(bot_mode_dm._live_intent_file(dm_file))
    if isinstance(payload, bytes):
        intent.write_bytes(payload)
    else:
        intent.write_text(json.dumps(payload), encoding="utf-8")
    return intent


def _dm(tmp_path, content="hello"):
    dm_file = tmp_path / "dm.txt"
    dm_file.write_text(content, encoding="utf-8")
    return dm_file


@pytest.mark.parametrize("raw", CORRUPT_PINNED_INTENTS, ids=lambda raw: raw.hex() or "empty")
def test_unreadable_pinned_intent_is_the_controlled_ambiguous_refusal(tmp_path, raw):
    """The pin is what every retry reads first: a truncated, mis-encoded or non-object intent
    must be the controlled ambiguous refusal — never a leaked decoder error, never a resend —
    and the file stays so an admission it may stand for is still evidenced."""
    from bots import dm_delivery as bot_mode_dm

    dm_file = _dm(tmp_path)
    intent = _pin(str(dm_file), raw)

    with pytest.raises(bot_mode_dm.LiveTargetIntentInvalidError, match="pinned live DM intent"):
        bot_mode_dm._admit_live_dm(None, str(dm_file))
    assert intent.read_bytes() == raw
    assert dm_file.read_text(encoding="utf-8") == "hello"


@pytest.mark.parametrize("payload", list(NOT_PINS.values()), ids=list(NOT_PINS))
def test_pinned_intent_of_the_wrong_shape_is_the_controlled_ambiguous_refusal(tmp_path, payload):
    from bots import dm_delivery as bot_mode_dm

    dm_file = _dm(tmp_path)
    pinned = payload(tmp_path)
    intent = _pin(str(dm_file), pinned)

    with pytest.raises(bot_mode_dm.LiveTargetIntentInvalidError, match="not a usable delivery pin"):
        bot_mode_dm._admit_live_dm(None, str(dm_file))
    assert json.loads(intent.read_text(encoding="utf-8")) == pinned
    assert dm_file.exists()


def test_pinned_intent_that_loses_the_create_race_is_read_through_the_same_check(tmp_path, monkeypatch):
    """The ``FileExistsError`` branch reads the intent another attempt pinned winning the
    exclusive create: a corrupt file there earns the same refusal, and survives it."""
    from bots import live_delivery as live
    from bots import dm_delivery as bot_mode_dm

    dm_file = _dm(tmp_path)
    intent = _pin(str(dm_file), b"{bad")
    real_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: False if self == intent else real_exists(self))
    monkeypatch.setattr(live, "find_canonical_live_owner", lambda home: _owner(tmp_path))

    with pytest.raises(bot_mode_dm.LiveTargetIntentInvalidError, match="is unreadable"):
        bot_mode_dm._admit_live_dm(tmp_path, str(dm_file))
    assert intent.read_bytes() == b"{bad"
    assert dm_file.exists()


def test_retried_runner_reports_a_corrupt_pin_as_ambiguous_and_keeps_both_files(tmp_path, capsys):
    """The runner's stdout is the sender's receipt: a corrupt pin is "do not resend" with its
    evidence retained, not the raw decoder error a sender could read as a failed delivery."""
    from bots import dm_delivery as bot_mode_dm

    dm_file = _dm(tmp_path)
    intent = _pin(str(dm_file), b"{bad")

    assert bot_mode_dm._run_delivery([sys.executable, "-c", "pass"], str(dm_file), stdin_file=False) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ambiguous"
    assert "pinned live DM intent" in payload["error"]
    assert "Do not resend" in payload["error"] and "safe to resend" not in payload["error"]
    assert intent.exists() and dm_file.exists()
