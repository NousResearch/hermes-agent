"""``hermes gateway stop`` kill-scoping: the service stops; nothing global gets killed.

Regression home for the fleet-host-only red (card t_16901f3c, seen while
reviewing PR #321): ``_cmd_stop`` probes ``find_gateway_pids()`` before the
systemd arm, and the real probe enumerates the live process table. For a
``gateway run`` candidate whose argv and environment carry no home identity,
``_matches_current_profile`` resolves the owner home through
``hermes_cli.dashboard_procs._hermes_home_for_pid`` -> ``get_active_profile``,
which reads ``<root>/active_profile`` — the REAL ``~/.hermes`` on any machine
that runs a gateway, which ``tests/home_io_guard.py`` (rightly) refuses. CI
runners have no gateway to find, so a green run there proves nothing about
this path; discovery here is scripted, never live.
"""

from types import SimpleNamespace

import pytest

import hermes_cli.gateway as gateway_cli


class TestGatewayStopCleanup:
    """Stop without ``--all``: systemd arm only, current-profile scoping only."""

    @pytest.fixture(autouse=True)
    def _no_live_process_enumeration(self, monkeypatch):
        """Class contract: the stop path's process discovery is scripted here.

        Any probe that still reaches the real scan trips this immediately
        instead of walking the host's process table (and, through it, the
        real ``~/.hermes``). Tests supply a scripted ``find_gateway_pids``.
        """

        def _no_scan(*args, **kwargs):
            raise AssertionError(
                "TestGatewayStopCleanup must not enumerate live processes; "
                "script gateway_cli.find_gateway_pids instead"
            )

        monkeypatch.setattr(gateway_cli, "_scan_gateway_pids", _no_scan)

    @pytest.mark.platforms("linux")
    def test_stop_only_kills_current_profile_by_default(self, tmp_path, monkeypatch):
        """Without --all, stop uses systemd (if available) and does NOT call
        the global kill_gateway_processes().

        Linux-gated: the routing under test is the systemd arm, and it is only
        reached when the host really isn't macOS/Windows (the old
        ``is_macos → False`` stub is gone).

        The scripted scan reports a live gateway PID, the fleet-host shape
        that made this test red only on real machines: production ``stop``
        then runs with a gateway found, exactly as it does on a box serving
        one.
        """
        unit_path = tmp_path / "hermes-gateway.service"
        unit_path.write_text("unit\n", encoding="utf-8")

        monkeypatch.setattr(gateway_cli, "supports_systemd_services", lambda: True)
        monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: unit_path)

        service_calls = []
        kill_calls = []
        scan_all_profiles = []

        def scripted_find_gateway_pids(exclude_pids=None, all_profiles=False):
            # The PID value is irrelevant to the arm under test; only the
            # scope each probe asked for is load-bearing.
            scan_all_profiles.append(bool(all_profiles))
            return [4242]

        monkeypatch.setattr(gateway_cli, "find_gateway_pids", scripted_find_gateway_pids)

        monkeypatch.setattr(gateway_cli, "systemd_stop", lambda system=False: service_calls.append("stop"))
        monkeypatch.setattr(
            gateway_cli,
            "kill_gateway_processes",
            lambda force=False, all_profiles=False: kill_calls.append(force) or 2,
        )

        gateway_cli.gateway_command(SimpleNamespace(gateway_command="stop"))

        assert service_calls == ["stop"]
        # Global kill should NOT be called without --all
        assert kill_calls == []
        # And no stop-path probe may widen the scan to every profile either.
        assert scan_all_profiles and not any(scan_all_profiles)
