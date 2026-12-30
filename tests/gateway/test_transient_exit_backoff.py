import pytest

import hermes_cli.config as cli_config
import hermes_cli.gateway as gateway_cli
from gateway import host_attach, status


def _install_ledger(monkeypatch, tmp_path):
    monkeypatch.setattr(status, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(gateway_cli, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(
        cli_config,
        "load_config",
        lambda: {"gateway": {"respawn_storm": {"max_starts": 100, "window_seconds": 120.0}}},
    )
    monkeypatch.setattr("hermes_startup_watchdog.kick_startup_watchdog", lambda: None)


def test_transient_backoff_grows_resets_and_caps(monkeypatch, tmp_path):
    _install_ledger(monkeypatch, tmp_path)
    now = [1000.0]
    sleeps = []

    def clock():
        return now[0]

    def transient_exit():
        gateway_cli._respawn_storm_backoff(
            transient_exit=True,
            transient_after=2,
            backoff_cap_s=15,
            clock=clock,
            sleep_fn=sleeps.append,
        )

    for _ in range(6):
        status.record_start_and_check_storm(clock=clock)
        transient_exit()

    assert sleeps == [5, 10, 15, 15, 15]

    status.record_start_and_check_storm(event="success", clock=clock)
    transient_exit()
    assert sleeps == [5, 10, 15, 15, 15]
    transient_exit()
    assert sleeps == [5, 10, 15, 15, 15, 5]


@pytest.mark.parametrize(
    ("outcome", "transient", "supervised", "exit_code", "backs_off"),
    [
        (host_attach.ATTACH, True, True, 75, True),
        (host_attach.ATTACH, True, False, 0, False),
        (host_attach.REFUSE, False, True, 78, False),
        (host_attach.REFUSE, True, True, 75, True),
    ],
)
def test_host_guard_backs_off_only_transient_exit(
    monkeypatch, outcome, transient, supervised, exit_code, backs_off
):
    decision = host_attach.HostAttachDecision(outcome, "decision", transient=transient)
    monkeypatch.setattr(host_attach, "decide", lambda *args, **kwargs: decision)
    monkeypatch.setattr(gateway_cli, "_running_under_gateway_supervisor", lambda: supervised)
    calls = []
    monkeypatch.setattr(
        gateway_cli, "_respawn_storm_backoff", lambda **kwargs: calls.append(kwargs)
    )

    with pytest.raises(SystemExit) as exc:
        gateway_cli._attach_to_host_gateway_or_guard(force=False)

    assert exc.value.code == exit_code
    assert calls == ([{"transient_exit": True}] if backs_off else [])


@pytest.mark.parametrize("transient", [True, False])
def test_refuse_start_backs_off_only_transient_decision(monkeypatch, transient):
    decision = host_attach.HostAttachDecision(
        host_attach.REFUSE, "refused", transient=transient
    )
    calls = []
    monkeypatch.setattr(
        host_attach,
        "_backoff_transient_host_attach",
        lambda: calls.append(transient),
        raising=False,
    )

    if transient:
        with pytest.raises(SystemExit) as exc:
            host_attach.refuse_start(decision)
        assert exc.value.code == 75
    else:
        assert host_attach.refuse_start(decision) is False

    assert calls == ([True] if transient else [])
