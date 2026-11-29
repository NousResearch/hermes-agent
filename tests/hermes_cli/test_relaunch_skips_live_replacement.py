"""#142117: the paused-set resume must not arm a restart watcher over a replacement already live.

The fleet restart stage arms its own detached watcher for a profile gateway
(``_prepare_profile_gateway_update_restart``). When the paused-set resume then arms a second
watcher for the same profile, both fire once the old PID exits, and the second respawn's
``gateway run --replace`` kills the first replacement mid-boot: the update owes a false
``gateway_restart`` follow-up and the Desktop times out minting the gateway WebSocket URL.

Contract: a gateway already live on the runtime's home (anything other than the paused PID)
skips the spawn but stays in the returned set, so ``_verify_relaunched_gateways_alive`` retires
the debt on that gateway's own readiness. With no live replacement the watcher is armed exactly
as before — the guard must never drop the relaunch obligation.
"""

from pathlib import Path

import pytest

from hermes_cli import gateway, gateway_windows
from hermes_cli import update_cmd_windows as ucw


def _probe(monkeypatch, live_pids):
    """Fake the home-scoped liveness probe, honouring the pid_filter the caller passes."""
    seen = {}

    def fake(*_a, **kw):
        seen.update(kw)
        filt = kw.get("pid_filter") or (lambda ps: list(ps))
        return filt(list(live_pids))

    monkeypatch.setattr(gateway_windows, "_live_gateway_pids", fake)
    return seen


def test_live_replacement_skips_watcher_and_retires_debt(monkeypatch):
    """The whole seam: resume sees the fleet stage's replacement already live on p1's home, arms
    no second watcher, and still retires p1's debt through the normal readiness verification."""
    from gateway import status as gateway_status
    from hermes_cli import main as hm
    from hermes_cli.profiles import get_profile_dir

    monkeypatch.setattr(hm, "_refresh_windows_gateway_launchers", lambda: None)
    monkeypatch.setattr(
        gateway, "launch_detached_profile_gateway_restart",
        lambda *_a: pytest.fail("a second --replace watcher must not be armed over a live replacement"),
    )
    seen = _probe(monkeypatch, [9999])
    monkeypatch.setattr(gateway_status, "_pid_exists", lambda _pid: False)
    monkeypatch.setattr(ucw, "_READY_CONFIRM_S", 0.0)
    monkeypatch.setattr(gateway_windows, "_write_start_attestation", lambda *_a, **_kw: None)

    token = {"resume_needed": True, "profiles": {"p1": 1111}, "unmapped": []}
    ucw._resume_paused_set(token)

    assert token["relaunched_profiles"] == ["p1"]
    assert token["profiles"] == {}
    assert token["resume_needed"] is False
    # The probe was scoped to p1's home and excluded the paused PID itself.
    assert seen["home"] == Path(get_profile_dir("p1"))
    assert seen["pid_filter"]([1111, 9999]) == [9999]


@pytest.mark.parametrize("live", [[], [1111]], ids=["nothing-live", "only-paused-pid-live"])
def test_watcher_still_armed_without_a_replacement(monkeypatch, live):
    """No replacement on the home (empty, or only the paused PID itself) ⇒ arm the watcher as
    before. The paused process is never its own replacement."""
    armed = []
    monkeypatch.setattr(
        gateway, "launch_detached_profile_gateway_restart", lambda p, o: armed.append((p, o)) or True
    )
    _probe(monkeypatch, live)

    launched, launched_unmapped = ucw._relaunch_paused_gateways({"p1": 1111}, [])

    assert armed == [("p1", 1111)]
    assert launched == {"p1": 1111}
    assert launched_unmapped == []


def test_probe_failure_still_arms_watcher(monkeypatch):
    """A liveness probe that raises reads as 'no replacement seen': the relaunch obligation must
    not be dropped on a probe error."""
    armed = []
    monkeypatch.setattr(
        gateway, "launch_detached_profile_gateway_restart", lambda p, o: armed.append((p, o)) or True
    )

    def boom(*_a, **_kw):
        raise OSError("probe denied")

    monkeypatch.setattr(gateway_windows, "_live_gateway_pids", boom)

    launched, _ = ucw._relaunch_paused_gateways({"p1": 1111}, [])

    assert armed == [("p1", 1111)]
    assert launched == {"p1": 1111}


@pytest.mark.parametrize("replacement_live", [True, False], ids=["live-replacement", "no-replacement"])
def test_unmapped_replay_skips_only_when_replacement_live(monkeypatch, replacement_live):
    """Sibling path: an unmapped argv whose replacement already matches the verifier's ready
    filter skips the replay; otherwise the replay is armed exactly as before."""
    replayed = []
    monkeypatch.setattr(
        gateway, "launch_detached_gateway_restart_by_cmdline",
        lambda o, a, home=None: replayed.append((o, a, home)) or True,
    )
    monkeypatch.setattr(gateway, "find_gateway_pids", lambda **_kw: [9999])
    match = [9999] if replacement_live else []
    monkeypatch.setattr(ucw, "_unmapped_ready_filter", lambda entry, taken: (lambda pids: match))

    entry = {"argv": ["python", "-m", "hermes_cli.main", "gateway", "run"], "pid": 1111, "home": "H"}
    launched, launched_unmapped = ucw._relaunch_paused_gateways({}, [entry])

    assert launched == {}
    assert launched_unmapped == [entry]
    assert replayed == ([] if replacement_live else [(1111, entry["argv"], "H")])
