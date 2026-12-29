"""Tests: cross-connection bot relay (bots/relay.py + message_agent route).

Connections ARE the peer set: every Desktop-connected gateway must be
message_agent-reachable. These tests pin the gateway-side plumbing —
roster validation, target resolution (incl. ambiguity), outbox claim
atomicity, reply write validation — and the two behavior contracts the
relay adds to message_agent:

- a target resolving against the Desktop-synced relay roster is queued as
  an envelope and acknowledged like any DM (fire-and-forget, waiter spawned);
- the legacy-SOUL dedupe (empty protocol section) NO LONGER strips the tool:
  the injection/execution gates key on managed-install, not section text.
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from bots import relay as bot_relay
from tools.message_agent_tool import (
    MESSAGE_AGENT_TOOL_NAME,
    ensure_message_agent_tool,
    message_agent_tool,
)


@pytest.fixture()
def root(tmp_path):
    return tmp_path


def _rows():
    return [
        {
            "profile": "default",
            "handle": "hermes",
            "connection_id": "cloud-1",
            "connection_label": "Hermes Cloud",
            "title": "Moxie",
            "description": "Main cloud agent",
        },
        {
            "profile": "researcher",
            "handle": "researcher",
            "connection_id": "ssh-vps",
            "connection_label": "VPS",
        },
    ]


# ── roster ───────────────────────────────────────────────────────────────────


def test_roster_roundtrip_and_validation(root):
    rows = _rows() + [
        {"profile": "", "handle": "x", "connection_id": "c"},  # no profile
        {"profile": "bad name!", "connection_id": "c"},  # bad charset
        "not-a-dict",
        {"profile": "default", "handle": "hermes", "connection_id": "cloud-1"},  # dupe
    ]
    count = bot_relay.write_remote_roster(root, rows)
    assert count == 2
    back = bot_relay.read_remote_roster(root)
    assert [r["profile"] for r in back] == ["default", "researcher"]
    assert back[0]["title"] == "Moxie"


def test_roster_read_missing_and_corrupt(root):
    assert bot_relay.read_remote_roster(root) == []
    base = bot_relay.relay_root(root)
    base.mkdir(parents=True)
    (base / bot_relay.ROSTER_FILE).write_text("{corrupt", encoding="utf-8")
    assert bot_relay.read_remote_roster(root) == []


def test_resolve_remote_target_forms(root):
    bot_relay.write_remote_roster(root, _rows())
    roster = bot_relay.read_remote_roster(root)
    assert bot_relay.resolve_remote_target("researcher", roster)["connection_id"] == "ssh-vps"
    assert bot_relay.resolve_remote_target("@hermes", roster)["profile"] == "default"
    # profile name resolves too
    assert bot_relay.resolve_remote_target("default", roster)["connection_id"] == "cloud-1"
    # exact connection-qualified form
    assert bot_relay.resolve_remote_target("hermes@cloud-1", roster)["profile"] == "default"
    # profile@connection — the form Desktop's mention middleware annotates
    # for remote bots (#97678); the UI alias form must not be required
    assert bot_relay.resolve_remote_target("default@cloud-1", roster)["profile"] == "default"
    assert bot_relay.resolve_remote_target("hermes@nope", roster) is None
    assert bot_relay.resolve_remote_target("ghost", roster) is None


def test_resolve_ambiguous_handle_across_connections(root):
    rows = _rows() + [
        {"profile": "researcher", "handle": "researcher", "connection_id": "cloud-1"}
    ]
    bot_relay.write_remote_roster(root, rows)
    roster = bot_relay.read_remote_roster(root)
    assert bot_relay.resolve_remote_target("researcher", roster) == "ambiguous"
    match = bot_relay.resolve_remote_target("researcher@ssh-vps", roster)
    assert match["connection_id"] == "ssh-vps"
    forms = bot_relay.remote_target_forms(roster)
    assert "researcher@ssh-vps" in forms and "researcher@cloud-1" in forms
    assert "hermes" in forms  # unique handle stays bare


DESKTOP_A = "a" * 32
DESKTOP_B = "b" * 32


def _local_row(title):
    """What every Desktop publishes for its OWN machine: the id is the registry constant `local`."""
    return {"profile": "default", "handle": "hermes", "connection_id": "local",
            "connection_label": "This device", "title": title}


def test_two_desktops_on_one_gateway_keep_their_own_rosters_and_envelopes(root):
    """A shared gateway with two Desktops attached. Each publishes the agents on ITS other
    connections under ITS registry ids, and every Desktop calls its own machine `local`, so a
    whole-file roster let the second erase the first's fleet, and an envelope addressed through one
    Desktop was claimed by whichever drained first — which then resolved `local` to its OWN machine
    and ran the turn there. Rosters are per publisher, and an envelope is claimable only by the
    Desktop that addressed it."""
    bot_relay.write_remote_roster(root, [_local_row("A's Mac"), _rows()[0]], DESKTOP_A)
    bot_relay.write_remote_roster(root, [_local_row("B's Mac")], DESKTOP_B)
    roster = bot_relay.read_remote_roster(root)

    assert sorted(r["title"] for r in roster if r["handle"] == "hermes" and r["connection_id"] == "local") == [
        "A's Mac", "B's Mac"], "one Desktop's sync erased the other's"

    for desktop, title in ((DESKTOP_A, "A's Mac"), (DESKTOP_B, "B's Mac")):
        target = next(r for r in roster if r["title"] == title)
        bot_relay.enqueue_envelope(root, target=target, message=f"for {title}",
                                   sender_profile="reviewer", sender_handle="reviewer")
    # A Desktop that predates the field publishes unowned rows; its envelopes carry no identity
    # and stay claimable by anyone, which is the single-Desktop behaviour.
    bot_relay.write_remote_roster(root, [{"profile": "legacy", "handle": "legacy",
                                          "connection_id": "old-box", "connection_label": "Old box"}])
    legacy_target = next(r for r in bot_relay.read_remote_roster(root) if r["handle"] == "legacy")
    bot_relay.enqueue_envelope(root, target=legacy_target, message="legacy",
                               sender_profile="reviewer", sender_handle="reviewer")

    claimed_a = bot_relay.claim_pending_envelopes(root, DESKTOP_A)

    assert sorted(e["message"] for e in claimed_a) == ["for A's Mac", "legacy"]
    # A claimed envelope is replayed on every drain until its reply lands; A's own stays with A
    # even unanswered, while the unowned one is anyone's until its reply is written.
    legacy_id = next(e["id"] for e in claimed_a if e["message"] == "legacy")
    bot_relay.write_reply(root, legacy_id, reply="done")
    assert [e["message"] for e in bot_relay.claim_pending_envelopes(root, DESKTOP_B)] == ["for B's Mac"]
    assert [e["message"] for e in bot_relay.claim_pending_envelopes(root, DESKTOP_B)] == ["for B's Mac"]
    assert [e["message"] for e in bot_relay.claim_pending_envelopes(root, DESKTOP_A)] == ["for A's Mac"]


def test_one_name_published_by_two_desktops_is_ambiguous_not_a_guess(root):
    """`local` names a different machine in each Desktop's registry, so the same target string can
    name two agents. Refuse, as a handle on two connections is refused: a message delivered to the
    wrong person's machine is strictly worse than an error."""
    bot_relay.write_remote_roster(root, [_local_row("A's Mac")], DESKTOP_A)
    bot_relay.write_remote_roster(root, [_local_row("B's Mac")], DESKTOP_B)
    roster = bot_relay.read_remote_roster(root)

    assert bot_relay.resolve_remote_target("hermes", roster) == "ambiguous"
    assert bot_relay.resolve_remote_target("hermes@local", roster) == "ambiguous"
    # One Desktop alone still resolves, exactly as before.
    only_a = [r for r in roster if r["desktop"] == DESKTOP_A]
    assert bot_relay.resolve_remote_target("hermes", only_a)["title"] == "A's Mac"


def test_a_desktop_that_starts_naming_itself_keeps_its_targets_addressable(root):
    """A Desktop update is the ordinary way a publisher changes: the old build synced with no
    identity, the new one syncs the same fleet with one. The unowned copy must not make every
    target a duplicate of itself."""
    bot_relay.write_remote_roster(root, _rows())
    bot_relay.write_remote_roster(root, _rows(), DESKTOP_A)

    roster = bot_relay.read_remote_roster(root)

    assert [(r["connection_id"], r["desktop"]) for r in roster] == [("cloud-1", DESKTOP_A), ("ssh-vps", DESKTOP_A)]
    assert bot_relay.resolve_remote_target("researcher", roster)["connection_id"] == "ssh-vps"


@pytest.mark.parametrize("named,local", [(DESKTOP_A, DESKTOP_B), (DESKTOP_B, DESKTOP_A)])
def test_same_install_different_routes(root, named, local):
    from bots.roster_probe import _remote_paragraph

    row = {**_local_row("Moxie"), "install": "c" * 32}
    bot_relay.write_remote_roster(root, [row], local)
    bot_relay.write_remote_roster(root, [{**row, "connection_id": "lab", "connection_label": "Lab"}], named)
    roster = bot_relay.read_remote_roster(root)
    for name in ("hermes", "default", "moxie", "hermes@lab", "hermes@local"):
        target = bot_relay.resolve_remote_target(name, roster)
        route, owner = ("local", local) if name.endswith("@local") else ("lab", named)
        env = bot_relay.enqueue_envelope(root, target=target, message="hi", sender_profile="ops", sender_handle="ops")
        assert (env["target_connection"], env["target_desktops"]) == (route, [owner])
    assert [e["target_connection"] for e in bot_relay.claim_pending_envelopes(root, local)] == ["local"]
    assert len(bot_relay.claim_pending_envelopes(root, named)) == 4
    paragraph = _remote_paragraph(root)
    assert paragraph.count("@moxie") == 1 and "on Lab" in paragraph and "This device" not in paragraph


def test_local_route_is_remote_to_the_receiving_gateway(root):
    from bots.roster_probe import _remote_paragraph

    row = {**_local_row("Moxie"), "install": "c" * 32}
    bot_relay.write_remote_roster(root, [row], DESKTOP_A)
    target = bot_relay.resolve_remote_target("moxie", bot_relay.read_remote_roster(root))
    assert target["connection_id"] == "local" and target["desktop"] == DESKTOP_A
    assert "on remote Desktop" in _remote_paragraph(root)

    bot_relay.write_remote_roster(root, [{**row, "connection_id": "lab", "online": False}], DESKTOP_B)
    roster = bot_relay.read_remote_roster(root)
    assert bot_relay.resolve_remote_target("moxie", roster)["desktop"] == DESKTOP_A
    assert bot_relay.resolve_remote_target("moxie@lab", roster)["online"] is False


@pytest.mark.parametrize("change", [{"install": ""}, {"install": "e" * 32}, {"profile": "other"}])
def test_distinct_or_unknown_remote_agents_keep_ambiguous_names(root, change):
    from bots.roster_probe import _remote_paragraph

    row = {**_local_row("Moxie"), "install": "c" * 32}
    bot_relay.write_remote_roster(root, [row], DESKTOP_A)
    bot_relay.write_remote_roster(root, [{**row, "connection_id": "lab", **change}], DESKTOP_B)
    roster = bot_relay.read_remote_roster(root)
    assert bot_relay.resolve_remote_target("moxie", roster) == "ambiguous"
    paragraph = _remote_paragraph(root)
    assert "@hermes@local" in paragraph and "@hermes@lab" in paragraph


def test_preferred_forms_keep_only_unique_route_even_when_offline():
    first = {**_local_row("Moxie"), "install": "c" * 32, "online": True}
    second = {**first, "install": "e" * 32}
    named = {**first, "connection_id": "lab", "online": False}
    roster = [first, second, named]

    assert bot_relay.preferred_remote_forms(roster, {"hermes"}) == [
        (named, "hermes@lab"), (second, "hermes@local"),
    ]
    assert bot_relay.resolve_remote_target("hermes@lab", roster) is named
    assert bot_relay.resolve_remote_target("hermes@local", roster) == "ambiguous"


def test_remote_identity_change_refreshes_bot_roster(root):
    from bots.roster_probe import capability_fingerprint

    row = {**_local_row("Moxie"), "install": "c" * 32}
    bot_relay.write_remote_roster(root, [row], DESKTOP_A)
    other = {**row, "connection_id": "lab"}
    bot_relay.write_remote_roster(root, [other], DESKTOP_B)
    before = capability_fingerprint(root)
    bot_relay.write_remote_roster(root, [{**other, "install": "e" * 32}], DESKTOP_B)
    assert capability_fingerprint(root) != before


def test_two_desktops_reaching_one_machine_share_the_target(root):
    """One person's laptop and desktop both register the team's cloud box as `cloud-1`. The rows
    carry the same machine hash, so the bots see one agent and either Desktop may deliver to it;
    the same id over two different machines stays a refusal."""
    row = {**_rows()[0], "install": "c" * 32}
    bot_relay.write_remote_roster(root, [row], DESKTOP_A)
    bot_relay.write_remote_roster(root, [row], DESKTOP_B)

    target = bot_relay.resolve_remote_target("hermes@cloud-1", bot_relay.read_remote_roster(root))
    env = bot_relay.enqueue_envelope(root, target=target, message="hi", sender_profile="ops", sender_handle="ops")

    assert env["target_desktops"] == [DESKTOP_A, DESKTOP_B]
    assert bot_relay.claim_pending_envelopes(root, "d" * 32) == []
    assert [e["id"] for e in bot_relay.claim_pending_envelopes(root, DESKTOP_B)] == [env["id"]]
    # Claimed, it is B's alone: A naming the sender's connection its own way would be refused as a
    # different admission of the same id, and could report that before B's delivery answers.
    assert bot_relay.claim_pending_envelopes(root, DESKTOP_A) == []
    assert [e["id"] for e in bot_relay.claim_pending_envelopes(root, DESKTOP_B)] == [env["id"]]

    bot_relay.write_remote_roster(root, [{**row, "install": "e" * 32}], DESKTOP_B)
    assert bot_relay.resolve_remote_target("hermes@cloud-1", bot_relay.read_remote_roster(root)) == "ambiguous"

    # A third Desktop reaching A's machine folds with A; B's different machine stays its own row.
    bot_relay.write_remote_roster(root, [row], "d" * 32)
    assert [r.get("desktops", [r["desktop"]]) for r in bot_relay.read_remote_roster(root)] == [
        [DESKTOP_A, "d" * 32], [DESKTOP_B]]


def test_a_claim_cut_short_is_finished_by_the_next_of_its_desktops(root):
    """Claiming a shared envelope is a rename and then a write. A gateway that stopped between the
    two leaves it claimed but still stamped for both: the next of them to drain becomes its
    courier, a Desktop it was never addressed through still gets nothing."""
    row = {**_rows()[0], "install": "c" * 32}
    bot_relay.write_remote_roster(root, [row], DESKTOP_A)
    bot_relay.write_remote_roster(root, [row], DESKTOP_B)
    target = bot_relay.resolve_remote_target("hermes@cloud-1", bot_relay.read_remote_roster(root))
    env = bot_relay.enqueue_envelope(root, target=target, message="hi", sender_profile="ops", sender_handle="ops")
    base = Path(root) / "bot_relay"
    (base / "outbox" / f"{env['id']}.json").rename(base / "claimed" / f"{env['id']}.json")

    assert bot_relay.claim_pending_envelopes(root, "d" * 32) == []
    assert [e["target_desktops"] for e in bot_relay.claim_pending_envelopes(root, DESKTOP_A)] == [[DESKTOP_A]]
    assert bot_relay.claim_pending_envelopes(root, DESKTOP_B) == []


def test_a_reply_stamp_two_desktops_rows_share_names_neither(root):
    """Two Desktops each publish `hermes@local` for their own machine. A DM relayed from one is
    stamped for the reply; picking either row's form would address the other Desktop's bot."""
    bot_relay.write_remote_roster(root, [_local_row("Ana's Mac")], DESKTOP_A)
    message = "Message from 🤖 Hermes (@hermes): hi"

    one = bot_relay.qualify_sender_stamp(message, "hermes", "local", bot_relay.read_remote_roster(root), {"hermes"})
    bot_relay.write_remote_roster(root, [_local_row("Bo's Mac")], DESKTOP_B)
    two = bot_relay.qualify_sender_stamp(message, "hermes", "local", bot_relay.read_remote_roster(root), {"hermes"})

    assert "(@ana-s-mac)" in one
    assert "(@hermes@local)" in two


def test_a_desktop_that_stopped_syncing_leaves_the_roster(root, monkeypatch):
    """Rows are only ever replaced by their own publisher, so a Desktop that closed for good (or
    was reinstalled under a new identity) would otherwise be listed forever, and messages to its
    agents would queue where nobody may drain them."""
    now = [1_000_000.0]
    monkeypatch.setattr(bot_relay.time, "time", lambda: now[0])
    bot_relay.write_remote_roster(root, [_local_row("A's Mac")], DESKTOP_A)
    bot_relay.write_remote_roster(root, [_rows()[1]], DESKTOP_B)

    now[0] += bot_relay.ROSTER_FRESH_SECONDS - 1
    bot_relay.write_remote_roster(root, [_rows()[1]], DESKTOP_B)
    assert len(bot_relay.read_remote_roster(root)) == 2

    now[0] += 2
    bot_relay.write_remote_roster(root, [_rows()[1]], DESKTOP_B)
    assert [r["desktop"] for r in bot_relay.read_remote_roster(root)] == [DESKTOP_B]


def test_a_profile_named_roster_holding_its_turn_lock_does_not_stall_the_sync(root):
    """`locks/` holds one turn lock per profile name, held for a whole turn; the roster's own lock
    must not be a name a profile can take."""
    with bot_relay.acquire_turn_lock(root, "roster", timeout_seconds=1):
        assert bot_relay.write_remote_roster(root, _rows(), DESKTOP_A) == 2


def test_a_claim_its_desktop_abandoned_still_times_out_for_the_sender(root, monkeypatch):
    """Desktop A claims its envelope and never comes back. Another Desktop must not deliver it,
    but its drain still settles the wait, or the sender's waiter never learns."""
    now = [1_000_000.0]
    monkeypatch.setattr(bot_relay.time, "time", lambda: now[0])
    bot_relay.write_remote_roster(root, [_local_row("A's Mac")], DESKTOP_A)
    target = bot_relay.resolve_remote_target("hermes", bot_relay.read_remote_roster(root))
    env = bot_relay.enqueue_envelope(root, target=target, message="hi", sender_profile="ops", sender_handle="ops")
    assert [e["id"] for e in bot_relay.claim_pending_envelopes(root, DESKTOP_A)] == [env["id"]]

    now[0] += bot_relay.REPLY_WAIT_SECONDS + 1
    assert bot_relay.claim_pending_envelopes(root, DESKTOP_B) == []

    reply = json.loads((bot_relay.relay_root(root) / bot_relay.REPLIES_DIR / f"{env['id']}.json").read_text())
    assert reply["reason"] == "delivery_timeout"


# ── outbox / replies ─────────────────────────────────────────────────────────


def test_enqueue_claim_replays_exact_identity_until_reply(root):
    bot_relay.write_remote_roster(root, _rows())
    roster = bot_relay.read_remote_roster(root)
    target = bot_relay.resolve_remote_target("researcher", roster)
    env = bot_relay.enqueue_envelope(
        root, target=target, message="hi", sender_profile="work", sender_handle="work"
    )
    assert re.match(r"^[0-9a-f]{32}$", env["id"])
    claimed = bot_relay.claim_pending_envelopes(root)
    assert [e["id"] for e in claimed] == [env["id"]]
    assert claimed[0]["target_connection"] == "ssh-vps"
    assert claimed[0]["message"] == "hi"
    # Reconnect replays the same admission identity, never a fresh turn.
    assert bot_relay.claim_pending_envelopes(root) == claimed
    bot_relay.write_reply(root, env['id'], reply='done')
    assert bot_relay.claim_pending_envelopes(root) == []


def test_claim_skips_non_dict_envelope(root):
    """A parseable-but-non-object outbox file must not reach the Desktop consumer or
    crash the claim sweep; the claim stays claimed so it is not re-queued."""
    bot_relay.write_remote_roster(root, _rows())
    roster = bot_relay.read_remote_roster(root)
    target = bot_relay.resolve_remote_target("researcher", roster)
    env = bot_relay.enqueue_envelope(
        root, target=target, message="hi", sender_profile="work", sender_handle="work"
    )
    base = bot_relay.relay_root(root)
    bad = base / bot_relay.OUTBOX_DIR / f"{'9' * 32}.json"
    bad.write_text('"not an envelope"', encoding="utf-8")
    claimed = bot_relay.claim_pending_envelopes(root)
    assert [e["id"] for e in claimed] == [env["id"]]
    assert not bad.exists() and (base / bot_relay.CLAIMED_DIR / bad.name).exists()


def test_write_reply_validates_envelope_id(root):
    with pytest.raises(ValueError):
        bot_relay.write_reply(root, "../../etc/passwd", reply="x")
    path = bot_relay.write_reply(root, "a" * 32, reply="pong")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["reply"] == "pong" and not data["error"]


def test_write_reply_keeps_the_first_settled_reply_for_an_envelope(root):
    """Idempotent by envelope id: a re-offered delivery's second outcome (or a late duplicate) must
    not displace the reply the waiter already read, so the answer never turns into an error."""
    env_id = "a" * 32
    first = bot_relay.write_reply(root, env_id, reply="the answer")
    second = bot_relay.write_reply(root, env_id, error="target busy", reason="target_busy")
    assert second == first
    record = json.loads(first.read_text(encoding="utf-8"))
    assert (record["reply"], record["error"], record["reason"]) == ("the answer", "", "")


def test_write_reply_reason_passthrough_and_classification(root):
    # explicit reason is persisted verbatim
    path = bot_relay.write_reply(root, "c" * 32, error="boom", reason="delivery_timeout")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["reason"] == "delivery_timeout" and data["error"] == "boom"
    # no reason given → classified from error text
    path = bot_relay.write_reply(root, "d" * 32, error="Error code: 429 - rate limit")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["reason"] == "provider_rate_limit"
    # success reply carries an empty reason
    path = bot_relay.write_reply(root, "e" * 32, reply="ok")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["reason"] == "" and data["reply"] == "ok"


def test_waiter_is_a_runner_entrypoint_the_approval_gate_lets_through(root):
    """The waiter is spawned through terminal_tool from the SENDER's turn. When a bot replies to a
    teammate from its own one-shot delivery turn, that turn runs under ``approvals.single_query_mode``
    (default ``deny``), and inline interpreter code is a flagged pattern — so the reply waiter was
    refused exactly when bots talked to each other, and the reply never woke the sender."""
    import shlex

    from approval.gate import detect_dangerous_command
    from bots.dm_delivery import runner_script

    env = {"id": "b" * 32, "target_handle": "researcher", "target_connection": "ssh-vps"}
    cmd = bot_relay.waiter_command(root, env)
    parts = shlex.split(cmd)

    assert detect_dangerous_command(cmd)[0] is False, cmd
    assert parts[1].endswith(Path(runner_script()).name) and parts[2] == "--wait-reply"
    assert parts[3] == str(bot_relay.relay_root(root) / bot_relay.REPLIES_DIR / f"{'b' * 32}.json")
    assert parts[4:] == ["@researcher on ssh-vps", str(bot_relay.REPLY_WAIT_SECONDS)]


def test_waiter_outlives_the_desktop_deliver_deadline():
    """The Desktop posts its timeout reply when RELAY_DELIVER_TIMEOUT_MS passes. A waiter that gave
    up first left that reply, and any turn finishing after minute 15, in a file nobody read (#93911).
    relay-deliver-budget.test.ts pins the TS constants against these Python ones.

    The re-offer window (#111021) sits between the two: only past the Desktop's deadline — and the
    gateway's own worst-case deliver hold, which ends before it — is a claimed envelope's silence
    provably a dead Desktop rather than a slow turn, and the waiter must still be listening when the
    ONE re-offered delivery hits its own Desktop deadline."""
    live_hold_s = bot_relay.TURN_WAIT_SECONDS_FALLBACK + bot_relay.TURN_ATTEMPT_TIMEOUT_SECONDS * bot_relay.TURN_MAX_ATTEMPTS
    desktop_budget_s = live_hold_s + bot_relay.DESKTOP_DELIVER_SETTLEMENT_MARGIN_SECONDS
    assert bot_relay.DESKTOP_DELIVER_TIMEOUT_SECONDS == desktop_budget_s
    assert bot_relay.REOFFER_AFTER_SECONDS > desktop_budget_s > live_hold_s
    assert bot_relay.REPLY_WAIT_SECONDS > bot_relay.REOFFER_AFTER_SECONDS + desktop_budget_s


@pytest.mark.parametrize(
    ("reply_file", "expected_code", "expected_tokens"),
    [
        ({"reply": "pong"}, 0, ["@researcher on ssh-vps", "pong"]),
        ({"reply": ""}, 0, ["@researcher on ssh-vps"]),
        ({"error": "turn failed", "reason": "provider_rate_limit"}, 1,
         ["@researcher on ssh-vps", "provider_rate_limit", "turn failed"]),
        ({"error": "turn failed"}, 1, ["@researcher on ssh-vps", "turn failed"]),
        (None, 1, ["@researcher on ssh-vps", "0.3s"]),
    ],
    ids=["reply", "empty-reply", "typed-error", "untyped-error", "gave-up"],
)
def test_waiter_prints_the_completion_notification_the_sender_wakes_on(root, capsys, reply_file, expected_code, expected_tokens):
    """The waiter's stdout IS the sender's completion notification: the reply, a typed failure the
    sender can branch on without parsing prose (#93091), or an honest give-up that names the budget."""
    from bots import dm_delivery as bot_mode_dm

    env = {"id": "d" * 32, "target_handle": "researcher", "target_connection": "ssh-vps"}
    reply_path = bot_relay.relay_root(root) / bot_relay.REPLIES_DIR / f"{env['id']}.json"
    reply_path.parent.mkdir(parents=True, exist_ok=True)
    if reply_file is not None:
        reply_path.write_text(json.dumps(reply_file), encoding="utf-8")

    code = bot_mode_dm._delivery_main(["--wait-reply", str(reply_path), "@researcher on ssh-vps", "0.3"])

    out = capsys.readouterr().out
    assert code == expected_code
    assert all(token in out for token in expected_tokens), out
    assert bot_mode_dm._delivery_main(["--wait-reply", str(reply_path)]) == 2




def test_roster_rejects_connection_id_outside_handle_charset(root):
    bad = [
        {"profile": "researcher", "handle": "researcher", "connection_id": "vps'); print(1)"},
        {"profile": "researcher", "handle": "researcher", "connection_id": "foo'bar"},
        {"profile": "researcher", "handle": "researcher", "connection_id": "ssh vps"},
        {"profile": "researcher", "handle": "researcher", "connection_id": "a" * 65},
    ]
    assert bot_relay.write_remote_roster(root, bad) == 0
    good = {
        "profile": "researcher",
        "handle": "researcher",
        "connection_id": "ssh-vps",
    }
    assert bot_relay.write_remote_roster(root, [good]) == 1


def test_hostile_roster_fields_ride_as_argv_data(root):
    """Envelope fields come from the Desktop-pushed roster — untrusted. They must never become
    source text: the waiter takes them as argv, so a payload shaped like Python is a label."""
    import shlex
    import subprocess

    inj = "x'); open(r'/tmp/pwned','w').write('pwned'); print('x"
    env = {"id": "c" * 32, "target_handle": "researcher", "target_connection": inj}
    cmd = bot_relay.waiter_command(root, env)
    parts = shlex.split(cmd)

    assert "-c" not in parts
    assert parts[4] == f"@researcher on {inj}"
    reply_path = bot_relay.relay_root(root) / bot_relay.REPLIES_DIR / f"{env['id']}.json"
    reply_path.parent.mkdir(parents=True, exist_ok=True)
    reply_path.write_text(json.dumps({"reply": "pong"}), encoding="utf-8")
    proc = subprocess.run(parts, capture_output=True, text=True, timeout=30, check=False)

    assert proc.returncode == 0 and proc.stdout.splitlines() == [f"Reply from @researcher on {inj}:", "pong"]


# ── message_agent integration: relay route + legacy-SOUL gate fix ───────────

import textwrap


def _managed_home(tmp_path, *, legacy_soul=False):
    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)
    d = home / "profiles" / "researcher"
    d.mkdir(parents=True, exist_ok=True)
    (d / "profile.yaml").write_text(
        textwrap.dedent(
            """\
            description: teammate for tests
            ui_meta:
              hermes-bots:
                shape: cloud
            """
        ),
        encoding="utf-8",
    )
    if legacy_soul:
        (home / "SOUL.md").write_text(
            "# Soul\n\n## Messaging other agents\nold shellout protocol\n",
            encoding="utf-8",
        )
    return home


class _FakeSessions:
    def __init__(self, title):
        self._title = title

    def get_title(self, _sid):
        return self._title


class _FakePersistence:
    """The agent's storage interface handle: its profile scope and the session title verb."""

    def __init__(self, home, title):
        self.scope = SimpleNamespace(profile_dir=home)
        self.sessions = _FakeSessions(title)


class _FakeAgent:
    def __init__(self, home, title="Bot Chat"):
        self.persistence = _FakePersistence(home, title)
        self.session_id = "sess-1"
        self._session_title_hint = None
        self._bot_mode_protocol = True
        self.tools: list = []
        self.valid_tool_names: set = set()


@pytest.fixture(autouse=True)
def _fresh_probe_cache():
    from bots import roster_probe as bot_mode_probe

    bot_mode_probe._reset_cache_for_tests()
    yield
    bot_mode_probe._reset_cache_for_tests()


def test_tool_injects_despite_legacy_soul_protocol(tmp_path):
    """A SOUL.md still carrying the plugin-appended protocol must not cost the TOOL (nor,
    since load-time stripping, the live section)."""
    from bots import roster_probe as bot_mode_probe

    home = _managed_home(tmp_path, legacy_soul=True)
    assert bot_mode_probe.get_bot_mode_protocol_section(home) != ""
    agent = _FakeAgent(home)
    assert ensure_message_agent_tool(agent) is True
    assert [t["function"]["name"] for t in agent.tools] == [MESSAGE_AGENT_TOOL_NAME]


def test_relay_route_queues_envelope_and_spawns_waiter(tmp_path, monkeypatch):
    home = _managed_home(tmp_path)
    bot_relay.write_remote_roster(home, [
        {"profile": "default", "handle": "hermes", "connection_id": "cloud-1",
         "connection_label": "Hermes Cloud", "title": "Moxie"},
    ])

    spawned = {}

    def _fake_spawn(command, label, *, task_id, agent, **_):
        spawned["command"] = command
        spawned["label"] = label
        return json.dumps({"status": "queued", "to": label})

    monkeypatch.setattr("bots.dm_delivery._spawn_delivery", _fake_spawn)
    agent = _FakeAgent(home)
    out = json.loads(message_agent_tool(target="hermes", message="ping", agent=agent))
    assert out.get("status") == "queued"
    assert "Hermes Cloud" in spawned["label"]
    # envelope landed in the outbox with attribution prefixed
    pending = bot_relay.claim_pending_envelopes(home)
    assert len(pending) == 1
    assert pending[0]["target_connection"] == "cloud-1"
    assert pending[0]["target_profile"] == "default"
    assert pending[0]["message"].startswith("Message from 🤖 hermes (@hermes): ping")
    # waiter watches this envelope's reply file
    assert pending[0]["id"] in spawned["command"]


def test_relay_route_ambiguous_target_errors_with_forms(tmp_path, monkeypatch):
    home = _managed_home(tmp_path)
    bot_relay.write_remote_roster(home, [
        {"profile": "scout", "handle": "scout", "connection_id": "cloud-1"},
        {"profile": "scout", "handle": "scout", "connection_id": "ssh-vps"},
    ])
    monkeypatch.setattr(
        "bots.dm_delivery._spawn_delivery",
        lambda *a, **k: json.dumps({"status": "queued"}),
    )
    agent = _FakeAgent(home)
    out = json.loads(message_agent_tool(target="scout", message="hi", agent=agent))
    assert "scout@cloud-1" in out.get("error", "") and "scout@ssh-vps" in out["error"]
    # connection-qualified form goes through
    out2 = json.loads(message_agent_tool(target="scout@ssh-vps", message="hi", agent=agent))
    assert out2.get("status") == "queued"


def test_two_desktops_rows_for_one_name_are_told_apart_by_the_bots_own_names(tmp_path, monkeypatch):
    """Connection ids are fixed per Desktop (`local` is always `local`), so rows two Desktops publish
    for one (connection, profile) differ only by the bot's own name. Named alike, the refusal says so
    instead of offering one form twice; named apart, each is addressed by its name and checked
    against ITS publisher's liveness. Two profiles of one Desktop sharing a title keep their forms."""
    home = _managed_home(tmp_path)
    agent = _FakeAgent(home)
    monkeypatch.setattr("bots.dm_delivery._spawn_delivery", lambda *a, **k: json.dumps({"status": "queued"}))
    bot_relay.write_remote_roster(home, [_local_row("Mac")], DESKTOP_A)
    bot_relay.write_remote_roster(home, [_local_row("Mac")], DESKTOP_B)

    alike = json.loads(message_agent_tool(target="hermes@local", message="hi", agent=agent))["error"]

    assert "different name" in alike and "disambiguate" not in alike

    bot_relay.write_remote_roster(home, [{**_local_row("Ana's Mac"), "online": True}], DESKTOP_A)
    bot_relay.write_remote_roster(home, [{**_local_row("Bo's Mac"), "online": False}], DESKTOP_B)

    apart = json.loads(message_agent_tool(target="hermes@local", message="hi", agent=agent))["error"]

    assert "ana-s-mac" in apart and "bo-s-mac" in apart
    assert json.loads(message_agent_tool(target="ana-s-mac", message="hi", agent=agent)).get("status") == "queued"
    assert json.loads(message_agent_tool(target="bo-s-mac", message="hi", agent=agent)).get("reason") == "runtime_offline"

    bot_relay.write_remote_roster(home, [], DESKTOP_B)
    bot_relay.write_remote_roster(home, [
        {"profile": "scout", "handle": "scout", "connection_id": "cloud-1", "title": "Ops Bot"},
        {"profile": "scout2", "handle": "scout2", "connection_id": "cloud-1", "title": "Ops Bot"},
    ], DESKTOP_A)

    twins = json.loads(message_agent_tool(target="ops-bot", message="hi", agent=agent))["error"]

    assert "different name" not in twins and "scout" in twins and "scout2" in twins

    # A clashing pair does not hide the form that already works.
    bot_relay.write_remote_roster(home, [_local_row("Mac"), {**_rows()[0], "title": "Cloud"}], DESKTOP_A)
    bot_relay.write_remote_roster(home, [_local_row("Mac")], DESKTOP_B)

    mixed = json.loads(message_agent_tool(target="hermes", message="hi", agent=agent))["error"]

    assert "different name" in mixed and "cloud" in mixed

    # One named, one not: the unnamed row's `hermes@local` matches both, so it is not offered.
    bot_relay.write_remote_roster(home, [_local_row("Alpha")], DESKTOP_A)
    bot_relay.write_remote_roster(home, [_local_row("")], DESKTOP_B)

    half = json.loads(message_agent_tool(target="hermes@local", message="hi", agent=agent))["error"]

    assert "different name" in half and "alpha" in half and "hermes@local." not in half


def test_a_mailbox_lock_that_cannot_be_taken_says_why(root, monkeypatch):
    """The session door reports this error as busy and logs the start of its text: the lock's own
    failure has to lead it, or a lock that can never be taken reads as one that is merely held."""
    base = Path(root) / "bot_relay"
    base.mkdir(parents=True, exist_ok=True)
    (base / "roster.json.lock").mkdir()  # the real lock cannot open this
    (base / "outbox.lock").mkdir()

    with pytest.raises(bot_relay.MailboxBusyError, match="^IsADirectoryError taking roster.json.lock"):
        bot_relay.write_remote_roster(root, _rows(), DESKTOP_A)
    with pytest.raises(bot_relay.MailboxBusyError, match="^IsADirectoryError taking outbox.lock"):
        bot_relay.claim_pending_envelopes(root, DESKTOP_A)

    class _Denied:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            try:
                raise PermissionError("denied")
            except PermissionError as exc:
                raise RuntimeError("file lock unavailable") from exc

    monkeypatch.setattr(bot_relay, "_FileLock", _Denied)

    with pytest.raises(bot_relay.MailboxBusyError, match="^PermissionError"):
        bot_relay.write_remote_roster(root, _rows(), DESKTOP_A)


def test_remote_default_is_addressable_by_its_title_slug(tmp_path, monkeypatch):
    """A remote ``default`` is ``@hermes`` like every gateway's own, so its Bot Mode title is the only
    bare form that singles it out: ``message_agent`` accepts the slug, the prompt roster offers it
    (never bare ``@hermes``, which is the LOCAL default), and the form does not depend on roster order."""
    from bots import roster_probe as bot_mode_probe

    home = _managed_home(tmp_path)
    rows = [
        {"profile": "default", "handle": "hermes", "connection_id": "vps-1", "title": "CoS Bot"},
        {"profile": "default", "handle": "hermes", "connection_id": "cloud-1", "title": "Ops Bot"},
        {"profile": "cos-bot", "handle": "cos-bot", "connection_id": "cloud-1", "title": "Other"},
    ]
    monkeypatch.setattr("bots.dm_delivery._spawn_delivery", lambda *a, **k: json.dumps({"status": "queued"}))
    agent = _FakeAgent(home)
    for order in (rows, rows[::-1]):
        bot_relay.write_remote_roster(home, order)
        roster = bot_relay.read_remote_roster(home)
        forms = dict(zip((r["connection_id"] + "/" + r["profile"] for r in roster),
                         bot_relay.remote_target_forms(roster, bot_mode_probe.local_taken_forms(home))))
        # an exact handle beats a colliding title slug; the collided title falls back to the qualified form
        assert forms == {"cloud-1/cos-bot": "cos-bot", "vps-1/default": "hermes@vps-1", "cloud-1/default": "ops-bot"}
        assert bot_relay.resolve_remote_target("cos-bot", roster)["profile"] == "cos-bot"
    out = json.loads(message_agent_tool(target="@ops-bot", message="ping", agent=agent))
    assert out.get("status") == "queued"
    [env] = bot_relay.claim_pending_envelopes(home)
    assert (env["target_connection"], env["target_profile"]) == ("cloud-1", "default")
    # a bare @hermes from the local default is the two remote defaults — offered under their reply-safe forms
    err = json.loads(message_agent_tool(target="hermes", message="ping", agent=agent))["error"]
    assert "hermes@vps-1" in err and "ops-bot" in err
    section = bot_mode_probe.get_bot_mode_protocol_section(home)
    assert "`@ops-bot`" in section and "`@hermes@vps-1`" in section and "- `@hermes` —" not in section




def test_protocol_section_lists_remote_teammates(tmp_path):
    from bots import roster_probe as bot_mode_probe

    home = _managed_home(tmp_path)
    bot_relay.write_remote_roster(home, [
        {"profile": "default", "handle": "hermes", "connection_id": "cloud-1",
         "connection_label": "Hermes Cloud", "title": "Moxie"},
    ])
    section = bot_mode_probe.get_bot_mode_protocol_section(home, force_refresh=True)
    # Offered under its title slug: bare `@hermes` is THIS gateway's own default (#103731).
    assert "`@moxie`" in section and "Hermes Cloud" in section


def test_capability_fingerprint_changes_with_relay_roster(tmp_path):
    from bots import roster_probe as bot_mode_probe

    home = _managed_home(tmp_path)
    before = bot_mode_probe.capability_fingerprint(home)
    bot_relay.write_remote_roster(home, [
        {"profile": "default", "handle": "hermes", "connection_id": "cloud-1"},
    ])
    after = bot_mode_probe.capability_fingerprint(home)
    assert before != after  # eternal Bot Chats refresh once on roster change


def test_remote_connection_id_change_refreshes_unchanged_paragraph(root):
    from bots.roster_probe import _remote_paragraph, capability_fingerprint

    row = _rows()[0]
    bot_relay.write_remote_roster(root, [row], DESKTOP_A)
    paragraph = _remote_paragraph(root)
    assert "`@moxie`" in paragraph
    before = capability_fingerprint(root)
    bot_relay.write_remote_roster(root, [{**row, "connection_id": "cloud-2"}], DESKTOP_A)
    assert _remote_paragraph(root) == paragraph
    assert capability_fingerprint(root) != before


# ── stale artifact sweep (housekeeping contract) ─────────────────────────────


def test_cleanup_bot_relay_artifacts_sweeps_stale_plaintext(tmp_path, monkeypatch):
    import os as _os
    import time as _time

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    target = {"profile": "scout", "handle": "scout", "connection_id": "cloud-1",
              "connection_label": "", "title": "", "description": ""}
    stale_env = bot_relay.enqueue_envelope(
        tmp_path, target=target, message="old secret",
        sender_profile="default", sender_handle="hermes",
    )
    fresh_env = bot_relay.enqueue_envelope(
        tmp_path, target=target, message="new secret",
        sender_profile="default", sender_handle="hermes",
    )
    base = bot_relay.relay_root(tmp_path)
    stale_reply = bot_relay.write_reply(tmp_path, stale_env["id"], reply="done")
    old = _time.time() - bot_relay.STALE_AFTER_SECONDS - 1
    _os.utime(base / bot_relay.OUTBOX_DIR / f"{stale_env['id']}.json", (old, old))
    _os.utime(stale_reply, (old, old))

    removed = bot_relay.cleanup_bot_relay_artifacts()

    assert removed == 2
    assert not (base / bot_relay.OUTBOX_DIR / f"{stale_env['id']}.json").exists()
    assert not stale_reply.exists()
    assert (base / bot_relay.OUTBOX_DIR / f"{fresh_env['id']}.json").exists()


def test_cleanup_bot_relay_artifacts_missing_dir_is_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "nope"))
    assert bot_relay.cleanup_bot_relay_artifacts() == 0


# ── #93091 item 2: offline fail-fast + drain-time TTL ────────────────────────

import os as _os2
import time as _time2


def _target(conn="cloud-1", profile="scout", handle="scout"):
    return {"profile": profile, "handle": handle, "connection_id": conn,
            "connection_label": "", "title": "", "description": ""}


def test_enqueue_fails_fast_when_row_explicitly_offline(root):
    bot_relay.write_remote_roster(root, [
        {"profile": "scout", "handle": "scout", "connection_id": "cloud-1",
         "online": False},
    ])
    roster = bot_relay.read_remote_roster(root)
    assert roster[0]["online"] is False  # additive field survives normalize
    with pytest.raises(bot_relay.EnvelopeRefusedError) as ei:
        bot_relay.enqueue_envelope(
            root, target=roster[0], message="hi",
            sender_profile="default", sender_handle="hermes",
        )
    assert ei.value.reason == "runtime_offline"
    assert "offline" in str(ei.value)
    # nothing was written to the outbox
    outdir = bot_relay.relay_root(root) / bot_relay.OUTBOX_DIR
    assert not outdir.exists() or list(outdir.glob("*.json")) == []


def test_enqueue_fails_fast_when_target_absent_from_fresh_roster(root):
    bot_relay.write_remote_roster(root, _rows())  # fresh, no 'scout' row
    with pytest.raises(bot_relay.EnvelopeRefusedError) as ei:
        bot_relay.enqueue_envelope(
            root, target=_target(), message="hi",
            sender_profile="default", sender_handle="hermes",
        )
    assert ei.value.reason == "runtime_offline"


def test_enqueue_fails_open_when_liveness_unknown(root):
    # 1. no roster ever synced → unknown → enqueue
    env = bot_relay.enqueue_envelope(
        root, target=_target(), message="hi",
        sender_profile="default", sender_handle="hermes",
    )
    assert (bot_relay.relay_root(root) / bot_relay.OUTBOX_DIR / f"{env['id']}.json").exists()
    # 2. fresh roster listing the target without an online flag → enqueue
    bot_relay.write_remote_roster(root, _rows())
    target = bot_relay.read_remote_roster(root)[1]  # researcher@ssh-vps
    env2 = bot_relay.enqueue_envelope(
        root, target=target, message="hello",
        sender_profile="default", sender_handle="hermes",
    )
    assert (bot_relay.relay_root(root) / bot_relay.OUTBOX_DIR / f"{env2['id']}.json").exists()


def test_drain_expires_old_envelope_with_queued_expired_reply(root):
    env = bot_relay.enqueue_envelope(
        root, target=_target(), message="too late",
        sender_profile="default", sender_handle="hermes",
    )
    base = bot_relay.relay_root(root)
    out_path = base / bot_relay.OUTBOX_DIR / f"{env['id']}.json"
    # backdate the envelope beyond the TTL
    env["created_at"] = int(_time2.time()) - bot_relay.DEFAULT_ENVELOPE_TTL_SECONDS - 10
    out_path.write_text(json.dumps(env), encoding="utf-8")

    claimed = bot_relay.claim_pending_envelopes(root)

    assert claimed == []  # not delivered
    assert not out_path.exists()  # expired outbox file removed
    reply = json.loads(
        (base / bot_relay.REPLIES_DIR / f"{env['id']}.json").read_text(encoding="utf-8")
    )
    assert reply["reason"] == "queued_expired"
    assert reply["error"]
    assert not reply["reply"]


def test_the_outbox_is_claimed_oldest_first(root):
    """Two DMs from one sender to one agent must arrive in the order they were sent. The Desktop
    delivers each target's claimed envelopes in the order this list gives them, one turn at a
    time, so the claim IS the delivery order — and sorting by filename ordered them by
    ``uuid4().hex``. The names here are forced into the reverse of the send order to pin that
    deterministically, which random ids reproduce half the time."""
    first = bot_relay.enqueue_envelope(
        root, target=_target(), message="do this first",
        sender_profile="default", sender_handle="hermes",
    )
    second = bot_relay.enqueue_envelope(
        root, target=_target(), message="then this",
        sender_profile="default", sender_handle="hermes",
    )
    outbox = bot_relay.relay_root(root) / bot_relay.OUTBOX_DIR
    now = _time2.time()
    for env, name, sent_at in ((first, "f" * 32, now - 2), (second, "0" * 32, now - 1)):
        path = outbox / f"{name}.json"
        (outbox / f"{env['id']}.json").rename(path)
        _os2.utime(path, (sent_at, sent_at))

    claimed = bot_relay.claim_pending_envelopes(root)

    assert [e["id"] for e in claimed] == [first["id"], second["id"]]
    assert [e["message"] for e in claimed] == ["do this first", "then this"]


def test_replayed_unanswered_dm_precedes_mail_queued_after_it(root):
    """A Desktop that reconnects before the first DM's reply drains it again as a replay, beside a
    second DM queued since. Both reach the target's delivery lane in this list's order, so the
    claimed-but-unanswered one (sent first) must come first — not after the fresh outbox row."""
    first = bot_relay.enqueue_envelope(
        root, target=_target(), message="do this first",
        sender_profile="default", sender_handle="hermes",
    )
    base = bot_relay.relay_root(root)
    now = _time2.time()
    _os2.utime(base / bot_relay.OUTBOX_DIR / f"{first['id']}.json", (now - 2, now - 2))
    assert [e["id"] for e in bot_relay.claim_pending_envelopes(root)] == [first["id"]]
    second = bot_relay.enqueue_envelope(
        root, target=_target(), message="then this",
        sender_profile="default", sender_handle="hermes",
    )
    _os2.utime(base / bot_relay.OUTBOX_DIR / f"{second['id']}.json", (now - 1, now - 1))

    drained = bot_relay.claim_pending_envelopes(root)

    assert [e["message"] for e in drained] == ["do this first", "then this"]
    assert [e["id"] for e in drained] == [first["id"], second["id"]]  # stable ids, no re-mint


def test_pre_upgrade_claim_settles_unknown_instead_of_stranding_its_waiter(root):
    """A claimed envelope from the old lane (no ``canonical_delivery_v1``) is never replayed into the
    authority, but its waiter must still resolve: once the old drain's re-offer point passes it gets
    a terminal ``unknown`` reply (not auto-retryable) and is never handed out again."""
    from bots.failure_reasons import UNKNOWN

    base = bot_relay._ensure_dirs(root)
    legacy = {"id": "a" * 32, "created_at": int(_time2.time()) - 60, "from_profile": "default",
              "from_handle": "hermes", "target_connection": "cloud-1", "target_profile": "default",
              "target_handle": "hermes", "message": "legacy"}
    path = base / bot_relay.CLAIMED_DIR / f"{legacy['id']}.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    reply_path = base / bot_relay.REPLIES_DIR / f"{legacy['id']}.json"
    claimed_at = _time2.time() - 60
    _os2.utime(path, (claimed_at, claimed_at))
    assert bot_relay.claim_pending_envelopes(root) == []
    assert not reply_path.exists()  # inside the old lane's in-flight window: no verdict yet

    claimed_at = _time2.time() - bot_relay.REOFFER_AFTER_SECONDS - 10
    _os2.utime(path, (claimed_at, claimed_at))
    assert bot_relay.claim_pending_envelopes(root) == []
    reply = json.loads(reply_path.read_text(encoding="utf-8"))
    assert reply["reason"] == UNKNOWN
    assert reply["error"] and not reply["reply"]


def test_drain_delivers_fresh_envelope_under_ttl(root):
    env = bot_relay.enqueue_envelope(
        root, target=_target(), message="on time",
        sender_profile="default", sender_handle="hermes",
    )
    claimed = bot_relay.claim_pending_envelopes(root)
    assert [e["id"] for e in claimed] == [env["id"]]
    # no spurious expiry reply for a delivered envelope
    base = bot_relay.relay_root(root)
    assert not (base / bot_relay.REPLIES_DIR / f"{env['id']}.json").exists()


def test_drain_ttl_zero_disables_expiry(root, monkeypatch):
    monkeypatch.setattr(bot_relay, "_envelope_ttl_seconds", lambda: 0)
    env = bot_relay.enqueue_envelope(
        root, target=_target(), message="never expires",
        sender_profile="default", sender_handle="hermes",
    )
    base = bot_relay.relay_root(root)
    out_path = base / bot_relay.OUTBOX_DIR / f"{env['id']}.json"
    env["created_at"] = int(_time2.time()) - 10 * 3600
    out_path.write_text(json.dumps(env), encoding="utf-8")
    claimed = bot_relay.claim_pending_envelopes(root)
    assert [e["id"] for e in claimed] == [env["id"]]


def test_invalid_ttl_config_falls_back_instead_of_breaking_drain(monkeypatch):
    monkeypatch.setattr(bot_relay, "_bot_mode_cfg", lambda *args, **kwargs: "not-a-number")

    assert bot_relay._envelope_ttl_seconds() == bot_relay.DEFAULT_ENVELOPE_TTL_SECONDS




def test_message_agent_surfaces_runtime_offline_refusal(tmp_path, monkeypatch):
    home = _managed_home(tmp_path)
    bot_relay.write_remote_roster(home, [
        {"profile": "default", "handle": "hermes", "connection_id": "cloud-1",
         "connection_label": "Hermes Cloud", "online": False},
    ])
    monkeypatch.setattr(
        "bots.dm_delivery._spawn_delivery",
        lambda *a, **k: json.dumps({"status": "queued"}),
    )
    agent = _FakeAgent(home)
    out = json.loads(message_agent_tool(target="hermes", message="ping", agent=agent))
    assert out.get("reason") == "runtime_offline"
    assert "offline" in out.get("error", "")
    # fail-fast means no envelope was queued
    assert bot_relay.claim_pending_envelopes(home) == []


@pytest.mark.parametrize(
    ("age_s", "refused"), [(bot_relay.ROSTER_FRESH_SECONDS + 5, True), (30, False)], ids=["stale", "fresh"])
def test_message_agent_refuses_a_stale_roster_instead_of_queueing_undrained(tmp_path, monkeypatch, age_s, refused):
    """The Desktop re-pushes the roster to every route it relays every 60 s and drains the same routes.
    A roster nobody refreshed for ROSTER_FRESH_SECONDS (the folder of a profile no Desktop route serves,
    left behind by an earlier route) still lists the teammate, but nothing drains the outbox: a queued
    DM would leave the sender's waiter running REPLY_WAIT_SECONDS with no reply. Refuse it at once.
    A fresh roster listing the same teammate still queues and starts one waiter."""
    home = _managed_home(tmp_path)
    bot_relay.write_remote_roster(home, [
        {"profile": "scout", "handle": "scout", "connection_id": "cloud-1", "connection_label": "Laptop"},
    ])
    then = _time2.time() - age_s
    _os2.utime(bot_relay.relay_root(home) / bot_relay.ROSTER_FILE, (then, then))
    spawned = []
    monkeypatch.setattr("bots.dm_delivery._spawn_delivery",
                        lambda *a, **k: spawned.append(a) or json.dumps({"status": "queued"}))
    out = json.loads(message_agent_tool(target="scout", message="ping", agent=_FakeAgent(home)))
    if not refused:
        assert out == {"status": "queued"}
        assert len(spawned) == 1
        assert [e["target_profile"] for e in bot_relay.claim_pending_envelopes(home)] == ["scout"]
        return
    assert out.get("reason") == "runtime_offline"
    assert "this profile's relay roster hasn't refreshed" in out.get("error", "")
    assert "Bot Mode is on" in out["error"]
    assert spawned == []
    outdir = bot_relay.relay_root(home) / bot_relay.OUTBOX_DIR
    assert not outdir.exists() or list(outdir.glob("*.json")) == []


# ── delivery turn author (HERMES_TURN_AUTHOR on the recipient turn) ──────────


def test_delivery_turn_author_from_envelope_sender_fields():
    author = bot_relay.delivery_turn_author("ops", "ops-bot")
    assert author == {"id": "bot:ops", "name": "ops-bot", "is_bot": True}
    # The display name falls back to the profile; the id never comes from the handle.
    assert bot_relay.delivery_turn_author("ops", "") == {"id": "bot:ops", "name": "ops", "is_bot": True}
    assert bot_relay.delivery_turn_author("", "ops-bot") is None
    assert bot_relay.delivery_turn_author(None, None) is None


def test_delivery_turn_author_qualifies_a_remote_sender_by_its_connection():
    """A relayed DM always crosses gateways, so the sender's connection id is part of the author id, ``local``
    included; the recipient's own ``ops`` is the only bare ``bot:ops``."""
    remote = bot_relay.delivery_turn_author("ops", "ops-bot", "cloud-1")
    assert remote == {"id": "bot:cloud-1/ops", "name": "ops-bot", "is_bot": True}
    assert bot_relay.delivery_turn_author("ops", "ops-bot", "local") == {"id": "bot:local/ops", "name": "ops-bot", "is_bot": True}
    # An older Desktop that sends no connection id still yields an author.
    assert bot_relay.delivery_turn_author("ops", "ops-bot", "") == {"id": "bot:ops", "name": "ops-bot", "is_bot": True}


def test_delivery_env_carries_only_the_given_author(monkeypatch):
    """The dispatcher's own HERMES_TURN_AUTHOR never reaches the child: dropped without an author, replaced with one."""
    from agent.turn_author import TURN_AUTHOR_ENV

    monkeypatch.setenv("HERMES_RELAY_TEST_MARKER", "kept")
    monkeypatch.setenv(TURN_AUTHOR_ENV, json.dumps({"id": "bot:previous", "name": "previous", "is_bot": True}))
    monkeypatch.setenv("HERMES_SESSION_KEY", "session-A")
    monkeypatch.setenv("HERMES_UI_SESSION_ID", "ui-A")
    monkeypatch.setenv("HERMES_SESSION_ID", "session-A")
    monkeypatch.setenv("HERMES_SESSION_PROFILE", "profile-A")
    # A session-* knob, not identity: stripping it would break the child's watcher tuning.
    monkeypatch.setenv("HERMES_SESSION_STALL_TIMEOUT", "97")

    assert TURN_AUTHOR_ENV not in bot_relay.delivery_env(None)
    env = bot_relay.delivery_env(bot_relay.delivery_turn_author("ops", "ops"))
    assert json.loads(env[TURN_AUTHOR_ENV]) == {"id": "bot:ops", "name": "ops", "is_bot": True}
    assert env["HERMES_RELAY_TEST_MARKER"] == "kept"
    assert "HERMES_SESSION_KEY" not in env
    assert "HERMES_UI_SESSION_ID" not in env
    assert "HERMES_SESSION_ID" not in env
    assert "HERMES_SESSION_PROFILE" not in env
    assert env["HERMES_SESSION_STALL_TIMEOUT"] == "97"


def test_delivery_env_under_multiplex_names_the_pinned_launch_home(tmp_path, monkeypatch):
    """A relayed DM into the launch profile spawns with the launch home and its secrets, even after a
    host mirrors another home into HERMES_HOME; a bound scope or home override still wins."""
    from agent.secret_scope import reset_secret_scope, set_multiplex_active, set_secret_scope
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    launch, mirrored = tmp_path / "launch", tmp_path / "mirrored"
    launch.mkdir()
    mirrored.mkdir()
    (launch / ".env").write_text("OPENROUTER_API_KEY=sk-launch\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    set_multiplex_active(True)  # pins the launch home
    monkeypatch.setenv("HERMES_HOME", str(mirrored))

    env = bot_relay.delivery_env(None, None)
    assert env["HERMES_HOME"] == str(launch)
    assert env["OPENROUTER_API_KEY"] == "sk-launch"

    token = set_secret_scope({"OPENROUTER_API_KEY": "sk-bound"})
    try:
        assert bot_relay.delivery_env(None, None)["OPENROUTER_API_KEY"] == "sk-bound"
    finally:
        reset_secret_scope(token)

    (mirrored / ".env").write_text("OPENROUTER_API_KEY=sk-override\n", encoding="utf-8")
    home_token = set_hermes_home_override(str(mirrored))
    try:
        env = bot_relay.delivery_env(None, None)
        assert (env["HERMES_HOME"], env["OPENROUTER_API_KEY"]) == (str(mirrored), "sk-override")
    finally:
        reset_hermes_home_override(home_token)


def test_delivery_env_single_profile_host_passes_the_process_env_through(tmp_path, monkeypatch):
    """Without multiplex nothing is pinned or overlaid: the child sees the process env as before."""
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=from-dotenv\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-shell")

    assert bot_relay.delivery_env(None, None)["OPENROUTER_API_KEY"] == "from-shell"
