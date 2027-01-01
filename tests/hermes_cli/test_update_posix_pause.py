"""POSIX pre-swap gateway pause: what survives a killed updater, and what a paused update asks.

Real processes and a real record; the live stop/restart of real gateways is proven by
``tests/e2e/core/upgrade/git/test_hostile_pause.py`` (a real ``hermes update`` in a sandbox).
"""

from __future__ import annotations

import json
import os
import plistlib
import signal
import subprocess
import sys
import threading
import time

import pytest

from tests.hermes_cli.test_update_pause_record import _child, _reap_children

_UNIT = {"kind": "systemd", "scope": "user", "unit": "hermes-gateway-p2probe.service", "pid": 4242}


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass
def test_a_killed_updaters_supervised_units_are_adopted_by_the_next_update(tmp_path):
    """The updater stopped a systemd unit and was SIGKILLed: the next ``hermes update`` must own
    restarting that unit (the record's only debt), never drop it."""
    owner = _child(f"""
        import time
        from hermes_cli import update_pause_record as r
        r.write(r.stamp_tree({{"platform": "posix", "resume_needed": True, "posix_units": [{_UNIT!r}]}}),
                owner=r.identity())
        print("written", flush=True)
        time.sleep(120)
    """, env={"HERMES_HOME": str(tmp_path)})
    assert owner.stdout.readline().strip() == "written"
    owner.send_signal(signal.SIGKILL)  # windows-footgun: ok — module skips on Windows
    owner.wait(timeout=10)

    nxt = _child("""
        import json
        from hermes_cli import update_pause_record as r
        adopted, claims = r.adopt_orphans()
        token = r.record_pause({"platform": "posix", "resume_needed": True, "unmapped": []}, adopted, claims)
        print(json.dumps({"units": token.get("posix_units"), "platform": token.get("platform")}))
    """, env={"HERMES_HOME": str(tmp_path)})
    out, _ = nxt.communicate(timeout=60)
    got = json.loads(out.strip().splitlines()[-1])
    assert got == {"units": [_UNIT], "platform": "posix"}, f"the adopted unit was lost: {got}"


@pytest.mark.platforms("posix")
def test_a_prompt_while_the_gateways_are_paused_takes_its_default_at_once(tmp_path, monkeypatch):
    """``/update`` relays prompts through the gateway; while this update holds it stopped nobody can
    answer, so the prompt must not park the update (and the downtime) for its 300 s timeout."""
    from hermes_cli import update_cmd, update_cmd_posix_pause

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(update_cmd_posix_pause, "_RUN", {"platform": "posix", "posix_stopped": True, "resume_needed": True})
    got: list[str] = []
    t = threading.Thread(target=lambda: got.append(update_cmd._gateway_prompt("Restore local changes now?", "n")),
                         daemon=True)
    t.start()
    t.join(timeout=10)
    assert got == ["n"], "a prompt waited for a gateway this update had stopped"
    assert not (tmp_path / ".update_prompt.json").exists()


_KILLED_AFTER_RECORDING = """
    import os, signal, sys
    from hermes_cli import update_cmd_posix_pause as m, update_pause_record as r
    pid, kind, asked, home = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", sys.argv[4]
    entry = {"pid": pid, "home": home}
    if kind == "systemd":
        entry.update(kind="systemd", scope="user", unit="hermes-gateway-p2probe.service", cgroup=None)
    else:
        entry["argv"] = ["hermes", "gateway", "run"]
    # Discovery is the seam (no real unit or install here); recording is the code under test.
    m._discover_systemd = lambda: [entry] if kind == "systemd" else []
    m._discover_launchd = lambda: []
    m._left_running = lambda units, jobs: (units, jobs, [])
    m._discover_bare = lambda service_pids: ([] if kind == "systemd" else [entry], [])
    def killed(token, entries):  # the update dies mid-stop, after (or before) asking this gateway
        if asked:
            r.mark_stop_sent(token, pid)
        os.kill(os.getpid(), signal.SIGKILL)  # windows-footgun: ok — POSIX-only test
    m._stop_gateways = killed
    m._pause(m._empty_token())
"""


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass  # the child imports the pause module; nothing runs `hermes update`
@pytest.mark.parametrize("asked", [False, True], ids=["never-asked", "asked"])
@pytest.mark.parametrize("kind", ["bare", "systemd"])
def test_a_killed_updates_record_owes_only_what_it_stopped(tmp_path, kind, asked):
    """The update recorded a live gateway, then died. One it never asked is still serving: the next
    launch must not relaunch a twin. One it asked may still be draining: held until it exits, never
    relaunched beside it. Both hold for bare and supervised entries alike, judged by the record's
    durable identity of the real process."""
    gateway = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                               stdin=subprocess.DEVNULL)
    try:
        owner = _child(_KILLED_AFTER_RECORDING, str(gateway.pid), kind, "1" if asked else "0", str(tmp_path),
                       env={"HERMES_HOME": str(tmp_path)})
        owner.wait(timeout=60)
        assert owner.returncode == -signal.SIGKILL, "premise: the update was not killed mid-stop"  # windows-footgun: ok — POSIX-only test
        probe = _child("""
            import json
            from hermes_cli import update_pause_record as r
            found = r.orphans()
            token = r.drop_never_stopped(dict(found[0][1]["token"])) if found else {}
            draining = r.split_draining(token) if found else {}
            pids = lambda t: sorted(e["pid"] for key in ("unmapped", "posix_units") for e in t.get(key) or [])
            print(json.dumps({"recorded": bool(found), "relaunched": pids(token), "held": pids(draining)}))
        """, env={"HERMES_HOME": str(tmp_path)})
        out, _ = probe.communicate(timeout=60)
        got = json.loads(out.strip().splitlines()[-1])
        assert got["recorded"], "premise: the killed update left no record"
        assert got["relaunched"] == [], f"a still-running gateway would be relaunched beside itself: {got}"
        assert got["held"] == ([gateway.pid] if asked else []), f"wrong restart debt: {got}"
    finally:
        gateway.kill()
        gateway.wait(timeout=10)


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes through a read-only dir")
@pytest.mark.parametrize("prior", [{}, {"pause_id": "adopted-1", "resume_needed": True}], ids=["fresh", "adopted"])
def test_a_record_that_cannot_be_written_leaves_the_update_unpaused_and_ungated(tmp_path, monkeypatch, prior):
    """No durable record, no stop. This attempt must leave nothing that arms the checkout's tree
    gate (its required record write would then refuse the update), and an adopted obligation must
    survive exactly as it was."""
    from hermes_cli import update_cmd_posix_pause as m
    gateway = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], stdin=subprocess.DEVNULL)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    entry = {"pid": gateway.pid, "argv": ["hermes", "gateway", "run"], "home": str(home)}
    monkeypatch.setattr(m, "_discover_systemd", list)
    monkeypatch.setattr(m, "_discover_launchd", list)
    monkeypatch.setattr(m, "_discover_bare", lambda service_pids: ([dict(entry)], []))
    monkeypatch.setattr(m, "_stop_gateways", lambda *a: pytest.fail("a gateway was stopped without a record"))
    token = {**m._empty_token(), **prior}
    before = json.loads(json.dumps(token))
    home.chmod(0o500)
    try:
        assert m._pause(token) is None
    finally:
        home.chmod(0o700)
        gateway.kill()
        gateway.wait(timeout=10)
    assert token == before, f"the failed attempt left state behind: {token}"


@pytest.mark.platforms("posix")
def test_a_gateway_still_working_past_the_wait_is_left_running_with_its_restart_pending(tmp_path, monkeypatch,
                                                                                        capsys):
    """Owner ruling: a non-forced update never stops live work. Both gateways took the drain and are
    still busy when the wait runs out: neither is stopped, SIGKILLed or relaunched beside itself by
    the rollback, and the update continues unpaused naming what each is still running."""
    from hermes_cli import update_cmd_posix_pause as m, update_pause_record as pause_record
    gateways = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], stdin=subprocess.DEVNULL)
                for _ in range(2)]
    home = tmp_path / "home"
    home.mkdir()
    (home / "gateway_state.json").write_text(json.dumps({"active_work": [
        {"kind": "chat", "session": "agent:main:telegram:dm:1", "elapsed_s": 75}]}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    unit = {"kind": "systemd", "scope": "user", "unit": "hermes-gateway-p2probe.service", "pid": gateways[0].pid,
            "cgroup": None, "home": str(home)}
    bare = {"pid": gateways[1].pid, "argv": ["hermes", "gateway", "run"], "home": str(home)}
    touched, reachable = [], []
    monkeypatch.setattr(m, "_discover_systemd", lambda: [dict(unit)])
    monkeypatch.setattr(m, "_discover_launchd", list)
    monkeypatch.setattr(m, "_left_running", lambda units, jobs: (units, jobs, []))
    monkeypatch.setattr(m, "_discover_bare", lambda service_pids: ([dict(bare)], []))
    monkeypatch.setattr(m, "_ask_to_drain", lambda entry: True)
    monkeypatch.setattr(m, "_drain_budget", lambda: 0.5)
    monkeypatch.setattr("hermes_cli.update_cmd_drain_report.drain_progress_reporter",
                        lambda *a, **k: lambda: reachable.append(pause_record.waiting_for_gateway(home)))
    real_resume = m.resume_paused_set

    def resume(token):  # a rollback restarts stopped siblings here, with the busy gateway still up
        reachable.append(("rollback", pause_record.waiting_for_gateway(home)))
        real_resume(token)

    monkeypatch.setattr(m, "resume_paused_set", resume)
    for name in ("_stop_unit", "_stop_job", "_start_unit", "_start_job", "_relaunch_bare"):
        monkeypatch.setattr(m, name, lambda *a, _n=name, **k: touched.append(_n) or 0)
    try:
        assert m._pause(m._empty_token()) is None
        assert [g.poll() for g in gateways] == [None, None], "a busy gateway was killed"
        assert reachable[0] is True, "new clients were refused while the update waited"
        assert reachable[-1] == ("rollback", False), "new clients could attach after the wait ended"
    finally:
        for g in gateways:
            g.kill()
            g.wait(timeout=10)
    assert touched == [], f"a busy gateway was stopped or a second copy started: {touched}"
    out = capsys.readouterr().out
    assert out.count("still running live work (chat turn agent:main:telegram:dm:1") == 2, out
    assert "`hermes update --force` stops it now" in out


@pytest.mark.platforms("posix")
def test_a_wait_cut_short_by_an_error_stops_admitting_clients_at_once(tmp_path, monkeypatch):
    """One gateway exits and stopping its unit fails, long before the deadline: the update goes on
    without the pause, so the sibling that still runs takes no new clients from there."""
    from hermes_cli import update_cmd_posix_pause as m, update_pause_record as pause_record
    done, busy = (subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], stdin=subprocess.DEVNULL)
                  for _ in range(2))
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    entries = [{"pid": p.pid, "home": str(home), "ct": None} for p in (done, busy)]
    token = pause_record.record_pause({**m._empty_token(), "resume_needed": True, "identities": {
        str(p.pid): pause_record.identity(p.pid)["ct"] for p in (done, busy)}}, None, [])
    seen = []

    def fail(entry):
        seen.append(pause_record.waiting_for_gateway(home))
        raise RuntimeError("unit stop failed")

    monkeypatch.setattr(m, "_ask_to_drain", lambda entry: True)
    monkeypatch.setattr(m, "_drain_budget", lambda: 60.0)
    monkeypatch.setattr(m, "_alive", lambda pid, ct=None: pid != done.pid)
    monkeypatch.setattr(m, "_disarm", fail)
    try:
        with pytest.raises(RuntimeError, match="unit stop failed"):
            m._stop_gateways(token, entries)
        assert seen == [True]
        assert not pause_record.waiting_for_gateway(home)
    finally:
        for g in (done, busy):
            g.kill()
            g.wait(timeout=10)


@pytest.mark.platforms("posix")
def test_a_replayed_gateway_keeps_its_own_exported_token_and_no_one_elses(tmp_path):
    """A named profile's hand-started gateway, replayed by an update launched under that profile,
    starts as the restart watcher started it: with the launcher's environment (an exported bot
    token may be its only credential). Any other profile, and the multiplexing root, never get it."""
    root = tmp_path / ".hermes"
    for name in ("alpha", "beta"):
        (root / "profiles" / name).mkdir(parents=True)
    probe = _child("""
        import json, sys
        from hermes_cli.update_cmd_posix_pause import _replay_env
        root = sys.argv[1]
        print(json.dumps({who: _replay_env(home).get("TELEGRAM_BOT_TOKEN") for who, home in (
            ("alpha", root + "/profiles/alpha"), ("beta", root + "/profiles/beta"), ("root", root))}))
    """, str(root), env={"HOME": str(tmp_path), "HERMES_HOME": str(root / "profiles" / "alpha"),
                         "TELEGRAM_BOT_TOKEN": "exported-alpha-token"})
    out, _ = probe.communicate(timeout=60)
    got = json.loads(out.strip().splitlines()[-1])
    assert got == {"alpha": "exported-alpha-token", "beta": None, "root": None}, got


@pytest.mark.platforms("posix")
def test_unknown_cgroup_membership_never_authorizes_stopping_the_unit():
    """A unit whose stop could kill this update stays running unless the update is PROVEN outside
    its cgroup; unreadable membership is unknown, never outside."""
    from hermes_cli.update_cmd_posix_pause import _escape_cgroup
    assert _escape_cgroup({"unit": "hermes-gateway-p2probe.service", "pid": 4242, "cgroup": None}) is False


@pytest.mark.platforms("macos")
@pytest.mark.live_system_guard_bypass
def test_a_launchd_job_is_paused_through_launchd_and_restarted_through_it(tmp_path):
    """A KeepAlive job merely killed is respawned by launchd on the old code mid-update; the pause
    boots it out (no respawn) and the restart bootstraps the same plist (a fresh PID)."""
    from hermes_cli.gateway import _launchd_print_service_pid
    from hermes_cli.update_cmd_posix_pause import _alive, _start_job, _stop_job
    label = f"ai.hermes.p2probe-{os.getpid()}"
    plist = tmp_path / f"{label}.plist"
    plist.write_bytes(plistlib.dumps({"Label": label, "ProgramArguments": ["/bin/sleep", "600"],
                                      "RunAtLoad": True, "KeepAlive": True}))
    domain = f"gui/{os.getuid()}"  # windows-footgun: ok — macOS-only test (platforms("macos"))
    if subprocess.run(["launchctl", "print", domain], capture_output=True, check=False).returncode:
        domain = f"user/{os.getuid()}"  # windows-footgun: ok — macOS-only test (platforms("macos"))

    def pid() -> int | None:
        return _launchd_print_service_pid(domain, label)[1]

    subprocess.run(["launchctl", "bootstrap", domain, str(plist)], check=True, timeout=30)
    try:
        deadline = time.monotonic() + 15
        while not pid() and time.monotonic() < deadline:
            time.sleep(0.2)
        first = pid()
        assert first, "premise: launchd never started the probe job"
        job = {"kind": "launchd", "label": label, "domain": domain, "plist": str(plist), "pid": first}
        _stop_job(job)
        time.sleep(3.0)  # KeepAlive would have respawned a merely-killed job by now
        assert not _alive(first, None) and not pid(), "the paused job is running again under launchd"
        _start_job(job)
        assert pid() and pid() != first, "the restart did not bring the job back under launchd"
    finally:
        subprocess.run(["launchctl", "bootout", f"{domain}/{label}"], capture_output=True, check=False)


@pytest.mark.platforms("posix")
def test_a_gateway_left_pending_by_the_pause_stays_pending_in_the_completion_process(tmp_path, monkeypatch, capsys):
    """The fleet restart runs in a fresh completion interpreter: the gateways the pause left running
    must reach it through the request's token, or it waits the full drain on the same busy gateway
    again. Restored by (pid, start time): a PID now held by another process is dropped."""
    from gateway.status import get_process_start_time
    from hermes_cli import update_cmd_posix_pause as m
    busy, recycled = (subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], stdin=subprocess.DEVNULL)
                      for _ in range(2))
    try:
        entries = [{"pid": p.pid, "ct": get_process_start_time(p.pid), "home": str(tmp_path)} for p in (busy, recycled)]
        entries[1]["ct"] += 1  # the pause saw an earlier process under this PID
        token = m._empty_token()
        m._leave_running(token, entries)
        request = json.dumps({"windows_resume": token})  # what the completion child reads
        probe = _child("""
            import json, sys
            from hermes_cli import update_cmd_posix_pause as m
            m.adopt_left_pending(json.loads(sys.argv[1])["windows_resume"])
            print(json.dumps(sorted(pid for pid in m.left_pending() if m.is_left_pending(pid))))
        """, request, env={"HERMES_HOME": str(tmp_path)})
        out, _ = probe.communicate(timeout=60)
        assert json.loads(out.strip().splitlines()[-1]) == [busy.pid], out
    finally:
        for p in (busy, recycled):
            p.kill()
            p.wait(timeout=10)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("case", ["lost", "busy", "cannot-stop"])
def test_isolated_listener_never_trades_a_live_owner_for_a_checkout_move(tmp_path, monkeypatch, case):
    from gateway import control_socket
    from hermes_cli import update_cmd_posix_pause as pause

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("webapp:\n  enabled: true\n  isolate_listener: true\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as owner:
        try:
            entry = {"pid": owner.pid, "home": str(home), "argv": ["hermes", "gateway", "run"]}
            supervised = case == "cannot-stop"
            unit = dict(entry, kind="systemd", scope="user", unit="hermes-gateway.service")
            monkeypatch.setattr(pause, "_discover_systemd", lambda: [unit] if supervised else [])
            monkeypatch.setattr(pause, "_escape_cgroup", lambda _: False)
            monkeypatch.setattr(pause, "_discover_launchd", list)
            monkeypatch.setattr(pause, "_discover_bare", lambda _: ([] if supervised else [dict(entry)], []))
            monkeypatch.setattr(pause, "_drain_budget", lambda: 0.0)
            ack = {"pausing": True, "pid": owner.pid} if case == "busy" else None
            monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda _: ack)
            cancelled = []
            monkeypatch.setattr(control_socket, "cancel_gateway_update_pause", lambda home, **kw:
                                cancelled.append(home) or {"cancelled": True})
            monkeypatch.setattr(pause, "_RUN", pause._empty_token())
            refused = pause.pause_at_commit_point()
            assert refused and "retry" in refused.lower()
            assert pause.pause_at_commit_point() == refused
            assert owner.poll() is None
            assert cancelled == ([home] if ack else [])
            assert not pause.gateways_paused()
        finally:
            owner.terminate()


@pytest.mark.platforms("linux")
def test_isolated_listener_discovery_failure_after_finding_owner_refuses_move(tmp_path, monkeypatch):
    from hermes_cli import update_cmd_posix_pause as pause

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("webapp:\n  enabled: true\n  isolate_listener: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    unit = {"kind": "systemd", "scope": "user", "unit": "hermes-gateway.service", "pid": os.getpid(), "home": str(home)}
    monkeypatch.setattr(pause, "_discover_systemd", lambda: [dict(unit)])
    monkeypatch.setattr(pause, "_discover_launchd", list)
    monkeypatch.setattr(pause, "_discover_bare", lambda _seen: (_ for _ in ()).throw(RuntimeError("proc read failed")))
    monkeypatch.setattr(pause, "_RUN", pause._empty_token())
    refused = pause.pause_at_commit_point()
    assert refused and "retry" in refused.lower()
    assert pause.pause_at_commit_point() == refused


@pytest.mark.platforms("linux")
def test_isolated_systemd_owner_retains_unit_home_when_process_env_unreadable(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gateway import control_socket
    from hermes_cli import gateway as gw, update_cmd_fleet as fleet, update_cmd_posix_pause as pause, update_fleet_scope as scope

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("webapp:\n  enabled: true\n  isolate_listener: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gw, "supports_systemd_services", lambda: True)
    monkeypatch.setattr(gw, "_ensure_user_systemd_env", lambda: None)
    monkeypatch.setattr(fleet, "_systemd_gateway_unit_listings",
                        lambda: [("user", ["systemctl", "--user"], SimpleNamespace(stdout="hermes-gateway.service\n"))])
    monkeypatch.setattr(fleet, "_for_each_systemd_gateway_unit",
                        lambda _out, process_unit, on_unit_timeout: process_unit("hermes-gateway.service"))
    monkeypatch.setattr(fleet, "_unit_main_pid", lambda _cmd, _name: os.getpid())
    monkeypatch.setattr(pause, "_unit_cgroup", lambda _cmd, _name: "/user.slice/hermes-gateway.service")
    monkeypatch.setattr(pause, "_home_of", lambda _pid: None)
    home_lookups = 0

    def _unit_home(_cmd, _name):
        nonlocal home_lookups
        home_lookups += 1
        return str(home)

    monkeypatch.setattr(scope, "systemd_unit_hermes_home", _unit_home)
    monkeypatch.setattr(scope, "systemd_unit_foreign_checkout", lambda _cmd, _name: None)
    monkeypatch.setattr(scope, "home_in_update_scope", lambda _h: True)
    monkeypatch.setattr(pause, "_left_running", lambda units, jobs: (units, jobs, []))
    monkeypatch.setattr(pause, "_discover_launchd", list)
    monkeypatch.setattr(pause, "_discover_bare", lambda _seen: ([], []))
    monkeypatch.setattr(pause, "_drain_budget", lambda: 0.0)
    real_wait = pause._wait_gone
    monkeypatch.setattr(pause, "_wait_gone", lambda pids, _t, born=None: real_wait(pids, 0.1, born))
    paused_homes = []
    monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda h: paused_homes.append(h) or None)
    stopped = []
    monkeypatch.setattr(pause, "_stop_unit", lambda entry: stopped.append(entry))
    monkeypatch.setattr(pause, "_RUN", pause._empty_token())
    refused = pause.pause_at_commit_point()
    assert home_lookups == 1
    assert paused_homes == [home]
    assert stopped == []
    assert refused and "retry" in refused.lower()


@pytest.mark.platforms("linux")
def test_adopted_live_isolated_owner_is_not_replayed_on_exit(tmp_path, monkeypatch):
    from hermes_cli import update_cmd_posix_pause as pause, update_cmd_windows as win, update_pause_record as pause_record

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as live_owner:
        try:
            dead_pid = 99999999
            while True:
                try:
                    os.kill(dead_pid, 0)
                    dead_pid += 1
                except ProcessLookupError:
                    break
            live_entry = {"pid": live_owner.pid, "home": str(home), "argv": ["hermes", "gateway", "run"],
                          "ct": 1, "_isolated_owner": True}
            dead_entry = {"pid": dead_pid, "home": str(tmp_path / "dead"), "argv": ["hermes", "gateway", "run"],
                          "ct": 1, "_isolated_owner": True}
            token = {
                "platform": "posix",
                "resume_needed": True,
                "unmapped": [live_entry, dead_entry],
                "unmapped_pids": [live_owner.pid, dead_pid],
                "posix_units": [],
                "identities": {str(live_owner.pid): pause_record.identity(live_owner.pid)["ct"],
                               str(dead_pid): "ct:0"},
                "stop_requested": [str(live_owner.pid), str(dead_pid)],
                "stop_sent": [str(live_owner.pid), str(dead_pid)],
            }
            pause_record.write(token, owner={"pid": dead_pid, "ct": "ct:0"})
            monkeypatch.setattr(pause_record, "tree_is_whole", lambda _tok: (True, ""))
            monkeypatch.setattr(pause_record, "runs_on_previous_dependencies", lambda: False)
            adopted = pause.arm_pause(no_gateway_restart=False)
            assert adopted is not None and adopted["resume_needed"] is True
            relaunched = []
            monkeypatch.setattr(pause, "_relaunch_bare", lambda entry: relaunched.append(entry["pid"]) or 424242)
            win._resume_windows_gateways_after_update(adopted)
            assert relaunched == [dead_pid]
            assert adopted["resume_needed"] is False
            stored = pause_record.read(pause_record.record_path())
            assert stored is not None
            assert [u["pid"] for u in stored["token"]["unmapped"]] == [live_owner.pid]
            assert stored["token"]["resume_needed"] is True
        finally:
            live_owner.terminate()


@pytest.mark.platforms("linux")
def test_keyboard_interrupt_during_guarded_pause_defers_live_owner(tmp_path, monkeypatch):
    from gateway import control_socket
    from hermes_cli import update_cmd_posix_pause as pause, update_cmd_windows as win, update_pause_record as pause_record

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("webapp:\n  enabled: true\n  isolate_listener: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as owner:
        try:
            entry = {"pid": owner.pid, "home": str(home), "argv": ["hermes", "gateway", "run"]}
            monkeypatch.setattr(pause, "_discover_systemd", list)
            monkeypatch.setattr(pause, "_discover_launchd", list)
            monkeypatch.setattr(pause, "_discover_bare", lambda _seen: ([dict(entry)], []))
            monkeypatch.setattr(pause, "_drain_budget", lambda: 5.0)
            real_wait = pause._wait_gone
            monkeypatch.setattr(pause, "_wait_gone", lambda pids, _t, born=None: real_wait(pids, 0.1, born))
            monkeypatch.setattr(control_socket, "pause_gateway_for_update",
                                lambda _h: {"pausing": True, "pid": owner.pid})
            cancel_checks = 0

            def _interrupt_in_drain():
                nonlocal cancel_checks
                cancel_checks += 1
                if cancel_checks >= 2:
                    raise KeyboardInterrupt()
                return False

            monkeypatch.setattr("hermes_cli.update_cancel_gate.is_cancel_requested", _interrupt_in_drain)
            token = pause._empty_token()
            monkeypatch.setattr(pause, "_RUN", token)
            relaunched = []
            monkeypatch.setattr(pause, "_relaunch_bare", lambda e: relaunched.append(e["pid"]) or 424242)
            with pytest.raises(KeyboardInterrupt):
                pause.pause_at_commit_point()
            assert cancel_checks == 2
            assert token["resume_needed"] is False
            assert not pause.gateways_paused()
            win._resume_windows_gateways_after_update(token)
            assert relaunched == []
            assert owner.poll() is None
            stored = pause_record.read(pause_record.record_path())
            assert stored is not None
            assert [u["pid"] for u in stored["token"]["unmapped"]] == [owner.pid]
        finally:
            owner.terminate()


@pytest.mark.platforms("linux")
def test_adopted_live_isolated_owner_missing_from_partial_scan_refuses_move(tmp_path, monkeypatch):
    from gateway.status import get_process_start_time
    from hermes_cli import update_cmd_posix_pause as pause, update_pause_record as pause_record

    iso_home = tmp_path / "iso"
    sib_home = tmp_path / "sib"
    iso_home.mkdir()
    sib_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(sib_home))
    with (
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as iso_owner,
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as sibling,
    ):
        try:
            token = {
                **pause._empty_token(),
                "resume_needed": True,
                "unmapped": [{"pid": iso_owner.pid, "home": str(iso_home), "argv": ["hermes", "gateway", "run"],
                              "ct": get_process_start_time(iso_owner.pid), "_isolated_owner": True}],
                "unmapped_pids": [iso_owner.pid],
                "identities": {str(iso_owner.pid): pause_record.identity(iso_owner.pid)["ct"]},
                "stop_requested": [str(iso_owner.pid)],
                "stop_sent": [str(iso_owner.pid)],
            }
            sib_entry = {"pid": sibling.pid, "home": str(sib_home), "argv": ["hermes", "gateway", "run"]}
            monkeypatch.setattr(pause, "_discover_systemd", list)
            monkeypatch.setattr(pause, "_discover_launchd", list)
            monkeypatch.setattr(pause, "_discover_bare", lambda _seen: ([dict(sib_entry)], []))
            stopped = []
            monkeypatch.setattr(pause, "_stop_gateways", lambda _tok, entries: stopped.extend(entries))
            monkeypatch.setattr(pause, "_RUN", token)
            refused = pause.pause_at_commit_point()
            assert refused and "retry" in refused.lower()
            assert stopped == []
            assert iso_owner.poll() is None
            assert sibling.poll() is None
        finally:
            iso_owner.terminate()
            sibling.terminate()


@pytest.mark.platforms("linux")
def test_adopted_isolated_owner_survives_lost_ack_after_config_disabled(tmp_path, monkeypatch):
    from gateway import control_socket
    from gateway.status import get_process_start_time
    from hermes_cli import update_cmd_posix_pause as pause, update_pause_record as pause_record

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("webapp:\n  enabled: true\n  isolate_listener: false\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as owner:
        try:
            entry = {"pid": owner.pid, "home": str(home), "argv": ["hermes", "gateway", "run"],
                     "ct": get_process_start_time(owner.pid)}
            token = {
                **pause._empty_token(),
                "resume_needed": True,
                "unmapped": [{**entry, "_isolated_owner": True}],
                "unmapped_pids": [owner.pid],
                "identities": {str(owner.pid): pause_record.identity(owner.pid)["ct"]},
                "stop_requested": [str(owner.pid)],
                "stop_sent": [str(owner.pid)],
            }
            monkeypatch.setattr(pause, "_discover_systemd", list)
            monkeypatch.setattr(pause, "_discover_launchd", list)
            monkeypatch.setattr(pause, "_discover_bare", lambda _seen: ([dict(entry)], []))
            monkeypatch.setattr(control_socket, "identify_gateway", lambda _h: None)
            monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda _h: None)
            real_wait = pause._wait_gone
            monkeypatch.setattr(pause, "_wait_gone", lambda pids, _t, born=None: real_wait(pids, 0.1, born))
            monkeypatch.setattr(pause, "_RUN", token)
            refused = pause.pause_at_commit_point()
            assert refused and "retry" in refused.lower()
            assert owner.poll() is None
            assert token["resume_needed"] is False
        finally:
            owner.terminate()


def _unused_pid() -> int:
    pid = 99999999
    while True:
        try:
            os.kill(pid, 0)
            pid += 1
        except ProcessLookupError:
            return pid


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("kind", ["bare", "systemd"])
@pytest.mark.parametrize("case", ["earlier-lost-ack", "already-stopping", "plan-restored", "cancel-during-wait"])
def test_refused_retry_preserves_an_earlier_updates_pending_restart(tmp_path, monkeypatch, kind, case):
    from contextlib import nullcontext
    from gateway import control_socket
    from gateway.status import get_process_start_time
    from hermes_cli import update_cmd_posix_pause as pause, update_cmd_windows as win, update_pause_record as record

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    pid = os.getpid()
    base = {"pid": pid, "home": str(tmp_path), "ct": get_process_start_time(pid)}
    if kind == "systemd":
        entry = {**base, "kind": "systemd", "scope": "user", "unit": "hermes-gateway.service"}
        bucket = "posix_units"
    else:
        entry = {**base, "argv": ["hermes", "gateway", "run"]}
        bucket = "unmapped"
    token = {
        **pause._empty_token(),
        "resume_needed": True,
        "unmapped_pids": [pid] if kind == "bare" else [],
        bucket: [{**entry, "_isolated_owner": True}],
        "stop_sent": [str(pid)],
        "stop_requested": [str(pid)],
        "identities": {str(pid): record.identity(pid)["ct"]},
    }
    ctx = (
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        if case == "earlier-lost-ack"
        else nullcontext()
    )
    with ctx as other:
        try:
            bare_entries = [entry] if kind == "bare" else []
            unit_entries = [entry] if kind == "systemd" else []
            if other is not None:
                if kind == "systemd":
                    unit_entries.insert(
                        0,
                        {
                            "pid": other.pid,
                            "home": str(tmp_path / "other"),
                            "kind": "systemd",
                            "scope": "user",
                            "unit": "hermes-gateway-other.service",
                            "ct": get_process_start_time(other.pid),
                            "_isolated_owner": True,
                        },
                    )
                else:
                    bare_entries.insert(
                        0,
                        {
                            "pid": other.pid,
                            "home": str(tmp_path / "other"),
                            "argv": ["hermes", "gateway", "run"],
                            "ct": get_process_start_time(other.pid),
                            "_isolated_owner": True,
                        },
                    )
            replies = {
                "already-stopping": {"pid": pid, "already_stopping": True},
                "plan-restored": {"pid": pid, "pausing": True, "adopted_existing": True},
                "cancel-during-wait": {"pid": pid, "pausing": True, "adopted_existing": True},
            }
            cancel_checks = 0

            def _cancel_in_wait() -> bool:
                nonlocal cancel_checks
                cancel_checks += 1
                return case == "cancel-during-wait" and cancel_checks >= 2

            replayed: list[int] = []
            monkeypatch.setattr(pause, "_RUN", token)
            monkeypatch.setattr(pause, "_discover_systemd", lambda: list(unit_entries))
            monkeypatch.setattr(pause, "_left_running", lambda units, jobs: (units, jobs, []))
            monkeypatch.setattr(pause, "_discover_launchd", list)
            monkeypatch.setattr(pause, "_discover_bare", lambda _: (list(bare_entries), []))
            monkeypatch.setattr(pause, "_drain_budget", lambda: 5.0 if case == "cancel-during-wait" else 0.0)
            monkeypatch.setattr(pause, "_wait_gone", lambda pids, *_: set(pids))
            monkeypatch.setattr(pause, "_stop_at_once", lambda _: pytest.fail("unexpected stop"))
            monkeypatch.setattr(pause, "_relaunch_bare", lambda e: replayed.append(e["pid"]) or 424242)
            monkeypatch.setattr(pause, "_start_unit", lambda e: replayed.append(e["pid"]) or 424242)
            monkeypatch.setattr("hermes_cli.update_cancel_gate.is_cancel_requested", _cancel_in_wait)
            monkeypatch.setattr(control_socket, "identify_gateway", lambda _: None)
            mid_unmapped_pids: list[list[int] | None] = []

            def _pause_reply(h):
                if h == tmp_path and kind == "bare":
                    mid = record.read(record.record_path())
                    mid_unmapped_pids.append(None if mid is None else list(mid["token"]["unmapped_pids"]))
                return replies.get(case) if h == tmp_path else None

            monkeypatch.setattr(control_socket, "pause_gateway_for_update", _pause_reply)
            monkeypatch.setattr(control_socket, "cancel_gateway_update_pause", lambda *a, **kw: {"plan_restored": True})

            assert pause.pause_at_commit_point()
            if case == "cancel-during-wait":
                assert cancel_checks == 2
            assert token["resume_needed"] is False
            win._resume_windows_gateways_after_update(token)
            assert replayed == []
            stored = record.read(record.record_path())
            assert stored is not None
            assert stored["token"]["resume_needed"] is True
            assert [u["pid"] for u in stored["token"][bucket]].count(pid) == 1
            if kind == "bare":
                assert stored["token"]["unmapped_pids"].count(pid) == 1
                if other is None:
                    assert mid_unmapped_pids == [[pid]]
            if other is not None:
                assert [u["pid"] for u in stored["token"][bucket]].count(other.pid) == 1
        finally:
            if other is not None:
                other.terminate()
                other.wait(timeout=10)


@pytest.mark.platforms("linux")
def test_refused_retry_clears_owned_cancelled_and_fresh_isolated_entries(tmp_path, monkeypatch):
    from gateway import control_socket
    from gateway.status import get_process_start_time
    from hermes_cli import update_cmd_posix_pause as pause, update_pause_record as record

    pid = os.getpid()

    # 1. Confirmed cancellation of this retry's own wait clears an earlier adopted isolated entry.
    home_owned = tmp_path / "owned"
    home_owned.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home_owned))
    entry = {"pid": pid, "home": str(home_owned), "argv": ["hermes", "gateway", "run"], "ct": get_process_start_time(pid)}
    token = {
        **pause._empty_token(),
        "resume_needed": True,
        "unmapped_pids": [pid],
        "unmapped": [{**entry, "_isolated_owner": True}],
        "stop_sent": [str(pid)],
        "stop_requested": [str(pid)],
        "identities": {str(pid): record.identity(pid)["ct"]},
    }
    monkeypatch.setattr(pause, "_RUN", token)
    monkeypatch.setattr(pause, "_discover_systemd", list)
    monkeypatch.setattr(pause, "_discover_launchd", list)
    monkeypatch.setattr(pause, "_discover_bare", lambda _: ([entry], []))
    monkeypatch.setattr(pause, "_drain_budget", lambda: 0.0)
    monkeypatch.setattr(pause, "_wait_gone", lambda pids, *_: set(pids))
    monkeypatch.setattr(control_socket, "identify_gateway", lambda _: None)
    monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda _: {"pid": pid, "pausing": True})
    monkeypatch.setattr(control_socket, "cancel_gateway_update_pause", lambda *a, **kw: {"cancelled": True})
    assert pause.pause_at_commit_point()
    assert record.read(record.record_path()) is None

    # 2. Fresh uncontacted isolated sibling after a lost ACK is dropped; lost-ACK owner stays.
    home_fresh = tmp_path / "fresh"
    home_fresh.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home_fresh))
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as lost:
        try:
            lost_entry = {
                "pid": lost.pid,
                "home": str(home_fresh / "lost"),
                "argv": ["hermes", "gateway", "run"],
                "_isolated_owner": True,
            }
            untouched = {
                "pid": pid,
                "home": str(home_fresh / "untouched"),
                "argv": ["hermes", "gateway", "run"],
                "_isolated_owner": True,
            }
            monkeypatch.setattr(pause, "_RUN", pause._empty_token())
            monkeypatch.setattr(pause, "_discover_bare", lambda _: ([lost_entry, untouched], []))
            monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda _: None)
            assert pause.pause_at_commit_point()
            stored = record.read(record.record_path())
            assert stored is not None
            assert [u["pid"] for u in stored["token"]["unmapped"]] == [lost.pid]
            assert stored["token"]["unmapped_pids"] == [lost.pid]
        finally:
            lost.terminate()
            lost.wait(timeout=10)

    # 3. Fresh already-stopping isolated owner is not retained as updater-owed debt.
    home_stopping = tmp_path / "stopping"
    home_stopping.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home_stopping))
    fresh_stopping = {
        "pid": pid,
        "home": str(home_stopping),
        "argv": ["hermes", "gateway", "run"],
        "_isolated_owner": True,
    }
    monkeypatch.setattr(pause, "_RUN", pause._empty_token())
    monkeypatch.setattr(pause, "_discover_bare", lambda _: ([fresh_stopping], []))
    monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda _: {"pid": pid, "already_stopping": True})
    assert pause.pause_at_commit_point()
    assert record.read(record.record_path()) is None


@pytest.mark.platforms("linux")
def test_drop_attempt_entries_identity_and_pid_normalization(tmp_path):
    from hermes_cli import update_cmd_posix_pause as pause

    prior_dup = {"pid": 500, "home": str(tmp_path), "argv": ["hermes"], "ct": 10, "_isolated_owner": True}
    attempt_dup = {"pid": 500, "home": str(tmp_path), "argv": ["hermes"], "ct": 10, "_isolated_owner": True}
    str_owned = {"pid": "600", "home": str(tmp_path), "argv": ["hermes"], "ct": 20, "_isolated_owner": True}
    older_incarnation = {"pid": 600, "home": str(tmp_path), "argv": ["hermes"], "ct": 19, "_isolated_owner": True}
    unknown_ct = {"pid": 600, "home": str(tmp_path), "argv": ["hermes"], "_isolated_owner": True}
    attempt_owned = {"pid": 600, "home": str(tmp_path), "argv": ["hermes"], "ct": 20, "_isolated_owner": True}
    both_unknown = {"pid": 700, "home": str(tmp_path), "argv": ["hermes"], "_isolated_owner": True}
    attempt_unknown = {"pid": 700, "home": str(tmp_path), "argv": ["hermes"], "_isolated_owner": True}
    pidless = {"argv": ["hermes"]}
    direct = {
        **pause._empty_token(),
        "unmapped": [
            prior_dup, attempt_dup, str_owned, older_incarnation, unknown_ct,
            attempt_owned, both_unknown, attempt_unknown, pidless,
        ],
    }
    pause._drop_attempt_entries(direct, [attempt_dup, attempt_owned, attempt_unknown, {"pid": None}], owned={600, 700})
    assert direct["unmapped"] == [prior_dup, older_incarnation, unknown_ct, both_unknown, pidless]
    assert direct["unmapped"][0] is prior_dup
    assert direct["unmapped_pids"] == [500, 600, 600, 700]


@pytest.mark.platforms("linux")
def test_unguarded_cancelled_retry_does_not_replay_live_non_isolated_gateway(tmp_path, monkeypatch):
    from gateway import control_socket
    from gateway.status import get_process_start_time
    from hermes_cli import update_cmd_posix_pause as pause, update_cmd_windows as win, update_pause_record as record

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    pid = os.getpid()
    entry = {"pid": pid, "home": str(tmp_path), "argv": ["hermes", "gateway", "run"], "ct": get_process_start_time(pid)}
    token = {
        **pause._empty_token(),
        "resume_needed": True,
        "unmapped_pids": [pid],
        "unmapped": [dict(entry)],
        "stop_sent": [str(pid)],
        "stop_requested": [str(pid)],
        "identities": {str(pid): record.identity(pid)["ct"]},
    }
    checks = 0

    def _cancel_in_wait() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 2

    replayed: list[int] = []
    monkeypatch.setattr(pause, "_RUN", token)
    monkeypatch.setattr(pause, "_discover_systemd", list)
    monkeypatch.setattr(pause, "_discover_launchd", list)
    monkeypatch.setattr(pause, "_discover_bare", lambda _: ([entry], []))
    monkeypatch.setattr(pause, "_drain_budget", lambda: 5.0)
    monkeypatch.setattr(pause, "_wait_gone", lambda pids, *_: set(pids))
    monkeypatch.setattr(pause, "_relaunch_bare", lambda e: replayed.append(e["pid"]) or 424242)
    monkeypatch.setattr("hermes_cli.update_cancel_gate.is_cancel_requested", _cancel_in_wait)
    monkeypatch.setattr(control_socket, "identify_gateway", lambda _: None)
    monkeypatch.setattr(
        control_socket,
        "pause_gateway_for_update",
        lambda _: {"pid": pid, "pausing": True, "adopted_existing": True},
    )
    monkeypatch.setattr(control_socket, "cancel_gateway_update_pause", lambda *a, **kw: {"plan_restored": True})

    assert pause.pause_at_commit_point()
    assert checks == 2
    assert token["resume_needed"] is False
    win._resume_windows_gateways_after_update(token)
    assert replayed == []
    assert record.read(record.record_path()) is None


@pytest.mark.platforms("linux")
def test_pause_appends_recycled_pid_and_preserves_dead_incarnation_on_cancel(tmp_path, monkeypatch):
    from gateway import control_socket
    from gateway.status import get_process_start_time
    from hermes_cli import update_cmd_posix_pause as pause, update_pause_record as record

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(record, "_live_update_elsewhere", lambda: False)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        pid = proc.pid
        live_ct = get_process_start_time(pid)
        assert live_ct is not None
        old_home = tmp_path / "old"
        new_home = tmp_path / "new"
        old_home.mkdir()
        new_home.mkdir()
        dead_entry = {
            "pid": pid,
            "home": str(old_home),
            "argv": ["hermes", "gateway", "run"],
            "ct": 1,
            "_isolated_owner": True,
        }
        live_entry = {
            "pid": pid,
            "home": str(new_home),
            "argv": ["hermes", "gateway", "run"],
            "ct": live_ct,
            "_isolated_owner": True,
        }
        token = {
            **pause._empty_token(),
            "resume_needed": True,
            "unmapped_pids": [pid],
            "unmapped": [dead_entry],
            "stop_sent": [str(pid)],
            "stop_requested": [str(pid)],
            "identities": {str(pid): "ct:0"},
        }
        seen_homes: list[list[str]] = []
        rollback_attempted: list[str] = []
        replayed: list[str] = []
        phase = {"retry": 1}

        def _pause_reply(_h):
            mid = record.read(record.record_path())
            seen_homes.append([] if mid is None else [u["home"] for u in mid["token"]["unmapped"]])
            if phase["retry"] == 2:
                proc.terminate()
                proc.wait(timeout=5)
            return {"pid": pid, "pausing": True}

        def _relaunch(entry):
            if phase["retry"] == 1:
                rollback_attempted.append(entry["home"])
                raise RuntimeError("transient rollback replay failure")
            replayed.append(entry["home"])
            return 424240 + len(replayed)

        monkeypatch.setattr(pause, "_RUN", token)
        monkeypatch.setattr(pause, "_RESTARTED", {"units": set(), "labels": set(), "pids": set()})
        monkeypatch.setattr(pause, "_discover_systemd", list)
        monkeypatch.setattr(pause, "_discover_launchd", list)
        monkeypatch.setattr(pause, "_discover_bare", lambda _: ([dict(live_entry)], []))
        monkeypatch.setattr(pause, "_drain_budget", lambda: 0.0 if phase["retry"] == 1 else 5.0)
        monkeypatch.setattr(pause, "_relaunch_bare", _relaunch)
        monkeypatch.setattr(control_socket, "identify_gateway", lambda _: None)
        monkeypatch.setattr(control_socket, "pause_gateway_for_update", _pause_reply)
        monkeypatch.setattr(control_socket, "cancel_gateway_update_pause", lambda *a, **kw: {"cancelled": True})

        assert pause.pause_at_commit_point()
        assert seen_homes == [[str(old_home), str(new_home)]]
        assert rollback_attempted == [str(old_home)]
        assert token["resume_needed"] is False
        stored = record.read(record.record_path())
        assert stored is not None
        assert [u["home"] for u in stored["token"]["unmapped"]] == [str(old_home)]
        assert stored["token"]["unmapped_pids"] == [pid]
        assert stored["token"]["identities"][str(pid)] == "ct:0"
        assert stored["token"]["resume_needed"] is True

        # Retry 2 adopts the orphaned dead-incarnation debt, drains the recycled process, and resumes both homes.
        phase["retry"] = 2
        record.write(stored["token"], owner={"pid": _unused_pid(), "ct": "ct:0"})
        token2 = pause.arm_pause(no_gateway_restart=False)
        assert token2 is not None
        assert [u["home"] for u in token2["unmapped"]] == [str(old_home)]
        assert token2["identities"][str(pid)] == "ct:0"
        assert pause.pause_at_commit_point() is None
        assert seen_homes == [[str(old_home), str(new_home)], [str(old_home), str(new_home)]]
        assert [u["home"] for u in token2["unmapped"]] == [str(old_home), str(new_home)]
        pause.resume_paused_set(token2)
        assert replayed == [str(old_home), str(new_home)]
        assert token2["unmapped"] == []
        assert token2["unmapped_pids"] == []
        assert token2["resume_needed"] is False
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.platforms("linux")
def test_recycled_pid_same_home_adopts_live_replacement_without_relaunch(tmp_path, monkeypatch):
    from gateway import control_socket, status as gateway_status
    from hermes_cli import update_cmd_posix_pause as pause, update_pause_record as record

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(record, "_live_update_elsewhere", lambda: False)
    home = tmp_path / "same"
    home.mkdir()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        pid = proc.pid
        live_ct = gateway_status.get_process_start_time(pid)
        assert live_ct is not None
        assert live_ct != 1
        dead_entry = {
            "pid": pid,
            "home": str(home),
            "argv": ["hermes", "gateway", "run", "--replace"],
            "ct": 1,
            "_isolated_owner": True,
        }
        live_entry = {
            "pid": pid,
            "home": str(home),
            "argv": ["hermes", "gateway", "run", "--replace"],
            "ct": live_ct,
            "_isolated_owner": True,
        }
        token = {
            **pause._empty_token(),
            "resume_needed": True,
            "unmapped_pids": [pid],
            "unmapped": [dead_entry],
            "stop_sent": [str(pid)],
            "stop_requested": [str(pid)],
            "identities": {str(pid): "ct:0"},
        }
        launched: list[list[str]] = []
        real_popen = subprocess.Popen

        def _spy_popen(cmd, *a, **kw):
            argv = list(cmd) if isinstance(cmd, (list, tuple)) else [str(cmd)]
            if os.path.basename(str(argv[0])) != "git":
                launched.append(argv)
                raise RuntimeError(f"unexpected launch: {argv}")
            return real_popen(cmd, *a, **kw)

        monkeypatch.setattr(pause, "_RUN", token)
        monkeypatch.setattr(pause, "_RESTARTED", {"units": set(), "labels": set(), "pids": set()})
        monkeypatch.setattr(pause, "_discover_systemd", list)
        monkeypatch.setattr(pause, "_discover_launchd", list)
        monkeypatch.setattr(pause, "_discover_bare", lambda _: ([dict(live_entry)], []))
        monkeypatch.setattr(pause, "_drain_budget", lambda: 0.0)
        monkeypatch.setattr(gateway_status, "live_gateway_pid_for_home", lambda h: pid if h == home else None)
        monkeypatch.setattr(pause.subprocess, "Popen", _spy_popen)
        monkeypatch.setattr(control_socket, "identify_gateway", lambda _: None)
        monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda _: {"pid": pid, "pausing": True})
        monkeypatch.setattr(control_socket, "cancel_gateway_update_pause", lambda *a, **kw: {"cancelled": True})

        assert pause.pause_at_commit_point()
        assert launched == []
        assert proc.poll() is None
        assert token["unmapped"] == []
        assert token["resume_needed"] is False
        assert record.read(record.record_path()) is None
        assert pause.already_restarted()["pids"] == set()

        # _gateway_on_home distinguishes absent, adoptable replacement, matching incarnation, and unknown birth stamp.
        assert pause._gateway_on_home(str(home), pid, live_ct) == ("same", pid)
        assert pause._gateway_on_home(str(home), pid, None) == ("unknown", pid)
        assert pause._gateway_on_home(str(home), pid, 1) == ("adopt", pid)
        assert pause._gateway_on_home(str(home), pid + 1, live_ct) == ("adopt", pid)
        assert pause._gateway_on_home(str(tmp_path / "other"), pid, 1) == ("absent", None)
        monkeypatch.setattr(gateway_status, "get_process_start_time", lambda _p: None)
        assert pause._gateway_on_home(str(home), pid, 1) == ("unknown", pid)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.platforms("linux")
def test_relaunch_bare_defers_isolated_same_pid_when_birth_stamp_unreadable(tmp_path, monkeypatch):
    from gateway import status as gateway_status
    from hermes_cli import update_cmd_posix_pause as pause, update_pause_record as record

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    home = tmp_path / "iso"
    home.mkdir()
    sibling_home = tmp_path / "sib"
    sibling_home.mkdir()
    launched: list[list[str]] = []

    def _spy_popen(cmd, *a, **kw):
        argv = list(cmd) if isinstance(cmd, (list, tuple)) else [str(cmd)]
        launched.append(argv)
        raise RuntimeError(f"unexpected launch: {argv}")

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    sibling = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        pid = proc.pid
        sib_pid = sibling.pid
        live_ct = gateway_status.get_process_start_time(pid)
        sib_ct = gateway_status.get_process_start_time(sib_pid)
        assert live_ct is not None and sib_ct is not None
        monkeypatch.setattr(gateway_status, "live_gateway_pid_for_home", lambda h: pid if h == home else None)
        monkeypatch.setattr(pause.subprocess, "Popen", _spy_popen)

        iso_entry = {
            "pid": pid,
            "home": str(home),
            "argv": ["hermes", "gateway", "run", "--replace"],
            "ct": 1,
            "_isolated_owner": True,
        }
        # Matching birth stamp and missing recorded birth stamp both refuse replay for isolated owners.
        with pytest.raises(pause.OwnerStillLive):
            pause._relaunch_bare({**iso_entry, "ct": live_ct})
        with pytest.raises(pause.OwnerStillLive):
            pause._relaunch_bare({**iso_entry, "ct": None})
        assert launched == []

        # Legacy (non-isolated) entry still proceeds to relaunch when same-PID birth stamp is unavailable.
        with pytest.raises(RuntimeError, match="unexpected launch"):
            pause._relaunch_bare({"pid": pid, "home": str(home), "argv": ["hermes", "gateway", "run"], "ct": None})
        assert launched == [["hermes", "gateway", "run"]]
        launched.clear()

        # Unreadable live birth stamp: _relaunch_bare raises OwnerStillLive, standalone & sibling rollback retain debt.
        monkeypatch.setattr(
            gateway_status,
            "get_process_start_time",
            lambda p: sib_ct if p == sib_pid else None,
        )
        with pytest.raises(pause.OwnerStillLive):
            pause._relaunch_bare(iso_entry)
        assert launched == []

        monkeypatch.setattr(pause, "_wait_gone", lambda pids, *_: set(pids))
        monkeypatch.setattr(pause, "_alive", lambda p, ct: p == sib_pid and ct == sib_ct)
        tok = {
            **pause._empty_token(),
            "pause_id": "p-unprovable",
            "posix_stopped": True,
            "resume_needed": True,
            "unmapped": [dict(iso_entry)],
            "unmapped_pids": [pid],
            "identities": {str(pid): "ct:0"},
        }
        record.write(tok)
        pause.rollback_cancelled_pause(tok)
        assert launched == []
        assert tok["resume_needed"] is False
        assert tok.get("resume_deferred")
        stored = record.read(record.record_path())
        assert stored is not None
        assert [u["pid"] for u in stored["token"]["unmapped"]] == [pid]
        assert stored["token"]["resume_needed"] is True
        record.discharge(tok)

        # Sibling still_stopping path must also retain the deferred isolated entry alongside the live sibling.
        sib_entry = {
            "pid": sib_pid,
            "home": str(sibling_home),
            "argv": ["hermes", "gateway", "run"],
            "ct": sib_ct,
            "_isolated_owner": True,
        }
        tok_sib = {
            **pause._empty_token(),
            "pause_id": "p-unprovable-sib",
            "posix_stopped": True,
            "resume_needed": True,
            "unmapped": [sib_entry, dict(iso_entry)],
            "unmapped_pids": [sib_pid, pid],
            "identities": {str(sib_pid): record.identity(sib_pid)["ct"], str(pid): "ct:0"},
        }
        record.write(tok_sib)
        pause.rollback_cancelled_pause(tok_sib)
        assert launched == []
        stored_sib = record.read(record.record_path())
        assert stored_sib is not None
        assert [u["pid"] for u in stored_sib["token"]["unmapped"]] == [sib_pid, pid]
        assert stored_sib["token"]["resume_needed"] is True
    finally:
        for child in (proc, sibling):
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


@pytest.mark.platforms("linux")
def test_restore_dropped_identities_and_deferred_rollback(tmp_path, monkeypatch):
    from hermes_cli import update_cmd_posix_pause as pause, update_pause_record as record

    old_kept = {"pid": 10, "_isolated_owner": True}
    old_no_prior = {"pid": 20, "kind": "systemd", "unit": "u.service", "_isolated_owner": True}
    still_active = {"pid": 30, "_isolated_owner": True}
    attempt_10 = {"pid": 10, "_isolated_owner": True}
    attempt_20 = {"pid": 20, "_isolated_owner": True}
    attempt_40 = {"pid": 40, "_isolated_owner": True}
    tok = {
        **pause._empty_token(),
        "unmapped": [old_kept, still_active],
        "posix_units": [old_no_prior],
        "identities": {"10": "ct:new", "20": "ct:new", "30": "ct:new", "40": "ct:new"},
    }
    pause._restore_dropped_identities(tok, {"10": "ct:0", "30": "ct:old", "40": "ct:old"}, [attempt_10, attempt_20, still_active, attempt_40])
    assert tok["identities"] == {"10": "ct:0", "30": "ct:new", "40": "ct:new"}

    # rollback_cancelled_pause must sync, not discharge, when resume_paused_set defers an unprovable isolated entry.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(pause, "_relaunch_bare", lambda _: pytest.fail("deferred isolated entry must not be replayed"))
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        pid = proc.pid
        entry = {"pid": pid, "home": str(tmp_path), "argv": ["hermes"], "ct": 1, "_isolated_owner": True}
        deferred_tok = {
            **pause._empty_token(),
            "pause_id": "p-defer",
            "posix_stopped": True,
            "resume_needed": True,
            "unmapped": [entry],
            "unmapped_pids": [pid],
            "identities": {str(pid): None},
        }
        record.write(deferred_tok)
        pause.rollback_cancelled_pause(deferred_tok)
        stored = record.read(record.record_path())
        assert stored is not None
        assert [u["pid"] for u in stored["token"]["unmapped"]] == [pid]
        assert stored["token"]["resume_needed"] is True
    finally:
        proc.kill()
        proc.wait(timeout=5)


@pytest.mark.platforms("linux")
def test_isolated_owner_survives_disabled_config_and_unreachable_identify_without_adopted_record(tmp_path, monkeypatch):
    from gateway import control_socket
    from gateway.webapp_listener import clear_isolated_owner, mark_isolated_owner
    from hermes_cli import update_cmd_posix_pause as pause

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("webapp:\n  enabled: true\n  isolate_listener: false\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    pid = os.getpid()
    entry = {"pid": pid, "home": str(home), "argv": ["hermes", "gateway", "run"]}
    monkeypatch.setattr(pause, "_RUN", pause._empty_token())
    monkeypatch.setattr(pause, "_discover_systemd", list)
    monkeypatch.setattr(pause, "_discover_launchd", list)
    monkeypatch.setattr(pause, "_discover_bare", lambda _: ([dict(entry)], []))
    monkeypatch.setattr(pause, "_drain_budget", lambda: 0.0)
    monkeypatch.setattr(pause, "_wait_gone", lambda pids, *_: set(pids))
    monkeypatch.setattr(pause, "_stop_at_once", lambda _: pytest.fail("isolated owner must not be killed"))
    monkeypatch.setattr(control_socket, "identify_gateway", lambda _: None)
    monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda _: None)

    marker = mark_isolated_owner(home)
    try:
        refused = pause.pause_at_commit_point()
        assert refused and "retry" in refused.lower()
        assert pause.pause_at_commit_point() == refused
    finally:
        clear_isolated_owner(marker)

    # Stale/recycled-PID marker (wrong start time) does not classify a legacy gateway as isolated.
    marker_path = home / ".webapp-isolated-owner.json"
    marker_path.write_text(json.dumps({"pid": pid, "ct": 1}), encoding="utf-8")
    assert pause._isolated_owner(entry) is False
    # Clearing a prior incarnation's marker must not remove a newer owner's marker.
    clear_isolated_owner((marker_path, pid, 2))
    assert marker_path.exists()
    # A symlink at the marker path is never followed.
    target = tmp_path / "target.json"
    target.write_text(json.dumps({"pid": pid, "ct": marker[2]}), encoding="utf-8")
    marker_path.unlink()
    marker_path.symlink_to(target)
    assert pause._isolated_owner(entry) is False


@pytest.mark.platforms("linux")
def test_consecutive_refused_retries_keep_single_adopted_isolated_entry(tmp_path, monkeypatch):
    from gateway import control_socket
    from gateway.status import get_process_start_time
    from hermes_cli import update_cmd_posix_pause as pause, update_pause_record as record

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    pid = os.getpid()
    dead_owner = {"pid": _unused_pid(), "ct": "ct:0"}
    base = {"pid": pid, "home": str(tmp_path), "argv": ["hermes", "gateway", "run"], "ct": get_process_start_time(pid)}
    seed = record.stamp_tree({
        **pause._empty_token(),
        "resume_needed": True,
        "unmapped_pids": [pid],
        "unmapped": [{**base, "_isolated_owner": True}],
        "stop_sent": [str(pid)],
        "stop_requested": [str(pid)],
        "identities": {str(pid): record.identity(pid)["ct"]},
    })
    record.write(seed, owner=dead_owner)

    monkeypatch.setattr(pause, "_discover_systemd", list)
    monkeypatch.setattr(pause, "_discover_launchd", list)
    monkeypatch.setattr(pause, "_discover_bare", lambda _: ([dict(base)], []))
    monkeypatch.setattr(pause, "_drain_budget", lambda: 0.0)
    monkeypatch.setattr(pause, "_wait_gone", lambda pids, *_: set(pids))
    monkeypatch.setattr(pause, "_stop_at_once", lambda _: pytest.fail("unexpected stop"))
    monkeypatch.setattr(control_socket, "identify_gateway", lambda _: None)
    mid_pause_pids: list[list[int] | None] = []

    def _pause_reply(_home):
        mid = record.read(record.record_path())
        mid_pause_pids.append(None if mid is None else list(mid["token"]["unmapped_pids"]))
        return {"pid": pid, "pausing": True, "adopted_existing": True}

    monkeypatch.setattr(control_socket, "pause_gateway_for_update", _pause_reply)

    # Retry 1: cancel arrives too late (neither cancelled nor restored) — entry stays owed once, not duplicated.
    monkeypatch.setattr(
        control_socket,
        "cancel_gateway_update_pause",
        lambda *a, **kw: {"cancelled": False, "plan_restored": False},
    )
    assert pause.arm_pause(no_gateway_restart=False) is not None
    assert pause.pause_at_commit_point()
    stored1 = record.read(record.record_path())
    assert stored1 is not None
    assert [u["pid"] for u in stored1["token"]["unmapped"]] == [pid]
    assert stored1["token"]["unmapped_pids"] == [pid]

    # Retry 2: adopts retry 1's record after retry 1 exits, then restores plan — still exactly one entry.
    record.write(stored1["token"], owner=dead_owner)
    monkeypatch.setattr(
        control_socket,
        "cancel_gateway_update_pause",
        lambda *a, **kw: {"cancelled": False, "plan_restored": True},
    )
    assert pause.arm_pause(no_gateway_restart=False) is not None
    assert pause.pause_at_commit_point()
    stored2 = record.read(record.record_path())
    assert stored2 is not None
    assert [u["pid"] for u in stored2["token"]["unmapped"]] == [pid]
    assert stored2["token"]["unmapped_pids"] == [pid]
    assert mid_pause_pids == [[pid], [pid]]


@pytest.mark.platforms("posix")
def test_a_pid_recycled_during_the_drain_wait_is_never_a_pending_restart():
    """Liveness is (pid, start time): a PID that now belongs to another process held no restart, so
    the caller's escalation stands instead of leaving it running as "restart pending"."""
    from gateway.status import get_process_start_time
    from hermes_cli.update_cmd_drain_report import restart_left_pending
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], stdin=subprocess.DEVNULL)
    try:
        born = get_process_start_time(child.pid)
        assert restart_left_pending(child.pid, start_time=born) is True, "premise: the signalled gateway is pending"
        assert restart_left_pending(child.pid, start_time=born + 1) is False
        assert restart_left_pending(child.pid, start_time=None) is False
    finally:
        child.kill()
        child.wait(timeout=10)


@pytest.mark.parametrize("fails", [False, True])
def test_default_plugins_install_before_the_paused_gateways_resume(monkeypatch, fails):
    """A default plugin's dependency sync must land before the resume, and its failure never
    keeps the gateways stopped (#166693)."""
    from hermes_cli import default_plugins, update_cmd, update_cmd_maint, update_completion

    calls: list[str] = []

    def install():
        calls.append("plugins")
        if fails:
            raise RuntimeError("catalog down")

    monkeypatch.setattr(update_cmd_maint, "_invalidate_live_plugin_catalog_caches", lambda: calls.append("invalidate"))
    monkeypatch.setattr(default_plugins, "install_and_record", install)
    monkeypatch.setattr(update_cmd._m(), "_resume_windows_gateways_after_update", lambda t: calls.append("resume"))
    update_completion._resume_paused_before_build({"windows_resume": {"resume_needed": True, "platform": "posix"}})
    assert calls == ["invalidate", "plugins", "resume"]


@pytest.mark.platforms("linux")
def test_deferred_isolated_owner_does_not_suppress_failed_sibling_backoff(tmp_path, monkeypatch):
    from gateway import status as gateway_status
    from hermes_cli import update_cmd_posix_pause as pause, update_pause_record as record

    assert "resume_deferred_keys" not in pause._empty_token()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(record, "_live_update_elsewhere", lambda: False)
    monkeypatch.setattr(record, "tree_is_whole", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(record, "runs_on_previous_dependencies", lambda *a, **kw: False)
    monkeypatch.setattr(pause, "_RESTARTED", {"units": set(), "labels": set(), "pids": set()})

    iso_home, sib_home, same_home = tmp_path / "iso", tmp_path / "sib", tmp_path / "same"
    for d in (iso_home, sib_home, same_home):
        d.mkdir()
    launched: list[list[str]] = []
    real_popen = subprocess.Popen

    def _spy_popen(cmd, *a, **kw):
        argv = list(cmd) if isinstance(cmd, (list, tuple)) else [str(cmd)]
        if argv[:1] == ["hermes"]:
            launched.append(argv)
            raise RuntimeError("boom")
        return real_popen(cmd, *a, **kw)

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        pid, sib_pid = proc.pid, _unused_pid()
        iso_entry = {"pid": pid, "home": str(iso_home), "argv": ["hermes", "gateway", "run", "--replace"],
                     "ct": 1, "_isolated_owner": True}
        sib_entry = {"pid": sib_pid, "home": str(sib_home), "argv": ["hermes", "gateway", "run", "--sib"], "ct": 1}
        same_pid_sib = {"pid": pid, "home": str(same_home), "argv": ["hermes", "gateway", "run", "--recycled"], "ct": 2}
        iso_key = next(iter(record._relaunch_keys({"unmapped": [iso_entry]})))
        sib_key = next(iter(record._relaunch_keys({"unmapped": [sib_entry]})))
        same_key = next(iter(record._relaunch_keys({"unmapped": [same_pid_sib]})))
        iso_probes: list[object] = []
        iso_owner_pid = [pid]

        def _live_for_home(home):
            if home == iso_home:
                iso_probes.append(home)
                return iso_owner_pid[0]
            return None

        monkeypatch.setattr(gateway_status, "live_gateway_pid_for_home", _live_for_home)
        monkeypatch.setattr(gateway_status, "get_process_start_time", lambda _p: None)
        monkeypatch.setattr(pause.subprocess, "Popen", _spy_popen)

        record.write({
            **pause._empty_token(),
            "pause_id": "p-a4",
            "resume_needed": True,
            "unmapped": [dict(iso_entry), dict(sib_entry), dict(same_pid_sib)],
            "unmapped_pids": [pid, sib_pid, pid],
            "identities": {str(pid): "ct:0", str(sib_pid): "ct:0"},
        }, owner=record.UNOWNED)

        record.recover(["status"])
        assert launched == [["hermes", "gateway", "run", "--sib"], ["hermes", "gateway", "run", "--recycled"]]
        assert len(iso_probes) == 1
        [claim] = record._claims(record.record_path())
        body = record.read(claim)
        assert body is not None
        saved = body["token"]
        assert "resume_deferred" not in saved and "resume_deferred_keys" not in saved and "recovery" not in saved
        assert saved["resume_needed"] is True
        assert saved["relaunch_retry"].get(sib_key, {}).get("attempts") == 1
        assert iso_key != same_key
        assert saved["relaunch_retry"].get(same_key, {}).get("attempts") == 1
        assert iso_key not in saved["relaunch_retry"]

        # Next launch skips both backed-off siblings (including recycled-PID sibling) and still probes iso.
        record.recover(["chat"])
        assert launched == [["hermes", "gateway", "run", "--sib"], ["hermes", "gateway", "run", "--recycled"]]
        assert len(iso_probes) == 2
        [claim] = record._claims(record.record_path())
        body2 = record.read(claim)
        assert body2 is not None
        saved2 = body2["token"]
        assert saved2["relaunch_retry"][sib_key]["attempts"] == 1
        assert saved2["relaunch_retry"][same_key]["attempts"] == 1
        assert iso_key not in saved2["relaunch_retry"]

        # Once iso adopts a replacement PID, iso clears while backed-off siblings stay owed.
        iso_owner_pid[0] = _unused_pid()
        record.recover(["doctor"])
        assert len(iso_probes) == 3
        [claim] = record._claims(record.record_path())
        body3 = record.read(claim)
        assert body3 is not None
        saved3 = body3["token"]
        assert [u["home"] for u in saved3["unmapped"]] == [str(sib_home), str(same_home)]
        assert set(saved3["relaunch_retry"]) == {sib_key, same_key}

        # Argv-less live isolated deferral emits resume_deferred_keys=[] (not None), so a failed sibling backs off.
        no_argv_iso = {"pid": pid, "home": str(iso_home), "ct": 1, "_isolated_owner": True}
        tok_empty: dict = {**pause._empty_token(), "unmapped": [dict(no_argv_iso), dict(sib_entry)],
                           "identities": {str(pid): record.identity(pid)["ct"], str(sib_pid): "ct:0"}}
        with pytest.raises(RuntimeError):
            pause.resume_paused_set(tok_empty)
        assert tok_empty["resume_deferred_keys"] == []
        record._back_off_unready(tok_empty, {sib_key}, {"profiles": {}, "unmapped": [], "posix_units": []})
        assert tok_empty["relaunch_retry"][sib_key]["attempts"] == 1

        # Calling resume_paused_set again clears stale resume_deferred / resume_deferred_keys when nothing defers.
        monkeypatch.setattr(pause, "_alive", lambda _p, _ct: False)
        tok_reuse: dict = {**pause._empty_token(), "pause_id": "p-a4-sync", "posix_stopped": True, "resume_needed": True,
                           "unmapped": [dict(iso_entry)], "unmapped_pids": [pid], "identities": {str(pid): "ct:0"}}
        iso_owner_pid[0] = pid
        record.write(tok_reuse)
        pause.rollback_cancelled_pause(tok_reuse)
        assert tok_reuse["resume_deferred_keys"] == [iso_key]
        rec_body = record.read(record.record_path())
        assert rec_body is not None and "resume_deferred_keys" not in rec_body["token"]
        iso_owner_pid[0] = _unused_pid()
        pause.resume_paused_set(tok_reuse)
        assert "resume_deferred" not in tok_reuse and "resume_deferred_keys" not in tok_reuse
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.platforms("linux")
def test_unlisted_in_scope_service_pid_guards_isolated_owner_without_bare_stop(tmp_path, monkeypatch):
    from gateway import control_socket
    from hermes_cli import gateway as gw, update_cmd_fleet as fleet, update_cmd_posix_pause as pause

    iso_home, bare_home = tmp_path / "iso", tmp_path / "bare"
    iso_home.mkdir()
    bare_home.mkdir()
    (iso_home / "config.yaml").write_text("webapp:\n  enabled: true\n  isolate_listener: true\n", encoding="utf-8")
    (bare_home / "config.yaml").write_text("webapp:\n  enabled: false\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    iso_pid, foreign_pid, bare_pid, known_pid = 41001, 41002, 41003, 41004
    service_pids_seen = [{iso_pid, foreign_pid}]
    found_pids = [[iso_pid, bare_pid]]
    scoped_calls: list[tuple[list[int], bool]] = []
    home_calls: list[int] = []
    homes: dict[int, str | None] = {iso_pid: str(iso_home), bare_pid: str(bare_home), known_pid: str(iso_home)}

    def _scoped(pids, *, keep=(), quiet: bool = False):
        del keep
        items = list(pids)
        scoped_calls.append((items, quiet))
        return [p for p in items if p != foreign_pid]

    def _find(*, exclude_pids=(), all_profiles: bool = False):
        del all_profiles
        return [p for p in found_pids[0] if p not in set(exclude_pids)]

    monkeypatch.setattr(gw, "_get_service_pids", lambda all_profiles=False: set(service_pids_seen[0]))
    monkeypatch.setattr(gw, "find_gateway_pids", _find)
    monkeypatch.setattr(gw, "_capture_gateway_argv", lambda p: ["hermes", "gateway", "run"] if p == bare_pid else None)
    monkeypatch.setattr(fleet, "_scoped_manual_gateway_pids", _scoped)
    monkeypatch.setattr(pause, "_home_of", lambda p: (home_calls.append(p), homes.get(p))[1])
    monkeypatch.setattr(pause, "_supervisor_markers", lambda _p: None)
    monkeypatch.setattr(pause, "_discover_systemd", list)
    monkeypatch.setattr(pause, "_discover_launchd", list)
    monkeypatch.setattr(pause, "_stop_at_once", lambda e: pytest.fail(f"unexpected stop: {e}"))
    monkeypatch.setattr(control_socket, "identify_gateway", lambda _h: None)

    # 1. In-scope isolated service PID missing from _discover_systemd refuses pause; foreign PID is skipped quietly.
    monkeypatch.setattr(pause, "_RUN", pause._empty_token())
    refused = pause.pause_at_commit_point()
    assert refused and str(iso_pid) in refused
    assert ([iso_pid, foreign_pid], True) in scoped_calls
    assert foreign_pid not in home_calls

    # 2. --force still excludes the unlisted service PID from bare stop targets.
    _, bare_force, _ = pause._pause_targets(force=True)
    assert [e["pid"] for e in bare_force] == [bare_pid]

    # 3. Legacy (non-isolated) unlisted service PID does not refuse and is not a bare stop target.
    (iso_home / "config.yaml").write_text("webapp:\n  enabled: true\n  isolate_listener: false\n", encoding="utf-8")
    _, bare_legacy, _ = pause._pause_targets(force=False)
    assert [e["pid"] for e in bare_legacy] == [bare_pid]

    # 4. Already-known service PID is not re-checked as an extra unpausable candidate.
    scoped_calls.clear()
    service_pids_seen[0] = {known_pid}
    found_pids[0] = [bare_pid]
    manual, _ = pause._discover_bare({known_pid})
    assert [e["pid"] for e in manual] == [bare_pid]
    assert all(not q for _, q in scoped_calls)

    # 5. Foreign-only extra service PID does not refuse even when isolated config exists.
    (iso_home / "config.yaml").write_text("webapp:\n  enabled: true\n  isolate_listener: true\n", encoding="utf-8")
    service_pids_seen[0] = {foreign_pid}
    _, bare_only, _ = pause._pause_targets(force=False)
    assert [e["pid"] for e in bare_only] == [bare_pid]

    # 6. Unreadable home on extra service PID is skipped cleanly.
    service_pids_seen[0] = {iso_pid}
    found_pids[0] = [iso_pid, bare_pid]
    homes[iso_pid] = None
    manual_none, _ = pause._discover_bare(set())
    assert [e["pid"] for e in manual_none] == [bare_pid]

    # 7. Partial discovery failure in find_gateway_pids still fails closed on the already-noted isolated service PID.
    homes[iso_pid] = str(iso_home)
    monkeypatch.setattr(gw, "find_gateway_pids", lambda **kw: (_ for _ in ()).throw(RuntimeError("proc failed")))
    with pytest.raises(pause.OwnerStillLive, match="Discovery failed"):
        pause._pause_targets(force=False)


@pytest.mark.platforms("linux")
def test_isolated_owner_checks_marker_and_config_while_starting_without_listener_pid(tmp_path, monkeypatch):
    from gateway import control_socket
    from gateway.webapp_listener import clear_isolated_owner, mark_isolated_owner
    from hermes_cli import update_cmd_posix_pause as pause

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    pid = os.getpid()
    entry = {"pid": pid, "home": str(home), "argv": ["hermes", "gateway", "run"]}
    ident: list[dict | None] = [None]
    monkeypatch.setattr(control_socket, "identify_gateway", lambda _h: ident[0])

    def _set_cfg(enabled: bool) -> None:
        (home / "config.yaml").write_text(f"webapp:\n  enabled: true\n  isolate_listener: {str(enabled).lower()}\n",
                                          encoding="utf-8")

    # Starting (with or without api_origin) and pre-api_origin draining fall back to config when marker is absent.
    _set_cfg(True)
    for payload in (
        {"pid": pid, "state": "starting"},
        {"pid": pid, "state": "starting", "api_origin": "http://127.0.0.1:8000"},
        {"pid": pid, "state": "draining"},
    ):
        ident[0] = payload
        assert pause._isolated_owner(entry) is True

    # End-to-end pause refuses instead of calling _stop_at_once while starting without listener_pid.
    ident[0] = {"pid": pid, "state": "starting"}
    monkeypatch.setattr(pause, "_RUN", pause._empty_token())
    monkeypatch.setattr(pause, "_discover_systemd", list)
    monkeypatch.setattr(pause, "_discover_launchd", list)
    monkeypatch.setattr(pause, "_discover_bare", lambda _: ([dict(entry)], []))
    monkeypatch.setattr(pause, "_wait_gone", lambda pids, *_: set(pids))
    monkeypatch.setattr(pause, "_stop_at_once", lambda _: pytest.fail("starting isolated owner must not be stopped"))
    monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda _: None)
    assert pause.pause_at_commit_point()

    # Post-boot draining (with api_origin) or ready/absent state (without listener_pid or marker) keeps legacy mode.
    for payload in (
        {"pid": pid, "state": "draining", "api_origin": "http://127.0.0.1:8000"},
        {"pid": pid, "state": "ready"},
        {"pid": pid},
    ):
        ident[0] = payload
        assert pause._isolated_owner(entry) is False

    # Mismatched PID is ignored (does not suppress config=True and does not grant listener_pid=True).
    ident[0] = {"pid": pid + 1, "state": "ready", "api_origin": "http://127.0.0.1:8000"}
    assert pause._isolated_owner(entry) is True
    _set_cfg(False)
    ident[0] = {"pid": pid + 1, "listener_pid": 1234}
    assert pause._isolated_owner(entry) is False
    ident[0] = {"pid": pid, "state": "starting"}
    assert pause._isolated_owner(entry) is False
    ident[0] = {"pid": pid, "state": "ready", "listener_pid": None}
    assert pause._isolated_owner(entry) is True

    # Live incarnation marker wins over a listener_pid-less identify even after config is disabled.
    marker = mark_isolated_owner(home)
    try:
        for payload in ({"pid": pid, "state": "starting"}, {"pid": pid, "state": "draining"},
                        {"pid": pid, "state": "ready"}):
            ident[0] = payload
            assert pause._isolated_owner(entry) is True
    finally:
        clear_isolated_owner(marker)


@pytest.mark.platforms("linux")
def test_bare_isolated_owner_uses_verified_home_after_sticky_profile_switch(tmp_path, monkeypatch):
    from gateway import control_socket, status
    from gateway.webapp_listener import clear_isolated_owner, mark_isolated_owner
    from hermes_cli import (
        dashboard_procs, gateway as gw, main_dashboard, profiles, update_cmd_fleet as fleet,
        update_cmd_posix_pause as pause, update_fleet_scope as scope,
    )

    user_home = tmp_path / "user"
    root = user_home / ".hermes"
    work = root / "profiles" / "work"
    other = root / "profiles" / "other"
    for folder, isolated in ((root, False), (work, True), (other, False)):
        folder.mkdir(parents=True)
        (folder / "config.yaml").write_text(
            f"webapp:\n  enabled: true\n  isolate_listener: {str(isolated).lower()}\n", encoding="utf-8",
        )
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "active_profile").write_text("other\n", encoding="utf-8")
    assert profiles.get_active_profile(root) == "other"

    pid = os.getpid()
    ct = status.get_process_start_time(pid)
    assert ct is not None
    argv: list[str] = ["hermes", "gateway", "run"]
    ledger_home: list[str | None] = [str(work)]
    monkeypatch.setattr(dashboard_procs, "_pid_environ", lambda p: {"HOME": str(user_home)} if p == pid else None)
    monkeypatch.setattr(main_dashboard, "_dashboard_cmdline_for_pid", lambda p: list(argv) if p == pid else None)
    monkeypatch.setattr(scope, "_ledger_gateway_home", lambda p: ledger_home[0] if p == pid else None)
    assert scope.gateway_pid_home(pid) == str(other)

    monkeypatch.setattr(gw, "_get_service_pids", lambda all_profiles=False: set())
    monkeypatch.setattr(gw, "find_gateway_pids", lambda **kw: [pid])
    monkeypatch.setattr(gw, "_capture_gateway_argv", lambda p: list(argv) if p == pid else None)
    monkeypatch.setattr(fleet, "_scoped_manual_gateway_pids", lambda pids, **kw: list(pids))
    monkeypatch.setattr(pause, "_supervisor_markers", lambda _p: None)
    monkeypatch.setattr(pause, "_discover_systemd", list)
    monkeypatch.setattr(pause, "_discover_launchd", list)
    monkeypatch.setattr(pause, "_drain_budget", lambda: 0.0)
    monkeypatch.setattr(pause, "_wait_gone", lambda pids, *_: set(pids))
    monkeypatch.setattr(pause, "_stop_at_once", lambda e: pytest.fail(f"isolated owner stopped: {e}"))
    monkeypatch.setattr(control_socket, "identify_gateway", lambda _h: None)
    monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda _h: None)

    # 1. Birth-verified spawn ledger witness beats switched sticky active_profile.
    assert pause._home_of(pid) == str(work)
    monkeypatch.setattr(pause, "_RUN", pause._empty_token())
    refused = pause.pause_at_commit_point()
    assert refused and "retry" in refused.lower()

    # 2. Launch-home gateway.pid witness (matching kind, pid, start_time, hermes_home) works without ledger.
    ledger_home[0] = None
    pid_file = work / "gateway.pid"
    for bad in (
        {"pid": pid, "kind": status._GATEWAY_KIND, "start_time": ct + 1, "hermes_home": str(work)},
        {"pid": pid, "kind": status._GATEWAY_KIND, "start_time": ct, "hermes_home": str(other)},
        {"pid": pid, "kind": "other", "start_time": ct, "hermes_home": str(work)},
    ):
        pid_file.write_text(json.dumps(bad), encoding="utf-8")
        assert pause._home_of(pid) is None
    pid_file.write_text(json.dumps({"pid": pid, "kind": status._GATEWAY_KIND, "start_time": ct,
                                    "hermes_home": str(work)}), encoding="utf-8")
    assert pause._home_of(pid) == str(work)
    monkeypatch.setattr(pause, "_RUN", pause._empty_token())
    assert pause.pause_at_commit_point()

    # 3. Incarnation-bound isolated-owner marker works even when gateway.pid is absent.
    pid_file.unlink()
    marker = mark_isolated_owner(work)
    try:
        assert pause._home_of(pid) == str(work)
        monkeypatch.setattr(pause, "_RUN", pause._empty_token())
        assert pause.pause_at_commit_point()
    finally:
        clear_isolated_owner(marker)

    # 4. With no witness, sticky active_profile is never guessed; the gateway is left alone, not SIGTERMed.
    assert pause._home_of(pid) is None
    manual, notices = pause._discover_bare(set())
    assert manual == []
    assert any("could not be proved" in line for line in notices)

    # 5. Explicit launch identity (-p other) is returned directly without relying on sticky profile.
    (root / "active_profile").write_text("work\n", encoding="utf-8")
    argv[:] = ["hermes", "-p", "other", "gateway", "run"]
    assert pause._home_of(pid) == str(other)


@pytest.mark.platforms("linux")
def test_leave_running_preserves_prior_isolated_entry_on_recycled_pid(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from hermes_cli import (
        gateway as gw, update_cmd_drain_report as drain_report,
        update_cmd_posix_pause as pause, update_pause_record as record,
    )

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    reused_pid, iso2_pid = 52001, 52002
    home_iso, home_legacy, home_iso2 = tmp_path / "iso", tmp_path / "legacy", tmp_path / "iso2"
    prior_iso_bare = {
        "pid": reused_pid, "ct": 10, "home": str(home_iso),
        "argv": ["hermes", "gateway", "run"], "_isolated_owner": True,
    }
    prior_iso_unit = {
        "kind": "systemd", "scope": "user", "unit": "hermes-gateway-iso.service",
        "pid": reused_pid, "ct": 10, "home": str(home_iso), "_isolated_owner": True,
    }
    token = {
        **pause._empty_token(),
        "unmapped": [dict(prior_iso_bare)],
        "posix_units": [dict(prior_iso_unit)],
        "unmapped_pids": [reused_pid],
        "identities": {str(reused_pid): "ct:10"},
        "resume_needed": True,
    }
    legacy_live = {"pid": reused_pid, "argv": ["hermes", "gateway", "run"], "home": str(home_legacy)}
    iso2_live = {"pid": iso2_pid, "argv": ["hermes", "gateway", "run"], "home": str(home_iso2)}

    monkeypatch.setattr(pause, "_RUN", token)
    monkeypatch.setattr(pause, "_LEFT_PENDING", {})
    monkeypatch.setattr(pause, "_discover_systemd", list)
    monkeypatch.setattr(pause, "_discover_launchd", list)
    monkeypatch.setattr(pause, "_discover_bare", lambda _seen: ([dict(legacy_live), dict(iso2_live)], []))
    monkeypatch.setattr(pause, "_isolated_owner", lambda e: e["pid"] == iso2_pid)
    monkeypatch.setattr(pause, "_ask_to_drain", lambda e: (e.__setitem__("_pause_owned", True), True)[1])
    monkeypatch.setattr(pause, "_alive", lambda pid, ct=None: pid == reused_pid and ct == 99)
    monkeypatch.setattr(pause, "_disarm", lambda _e: None)
    monkeypatch.setattr(pause, "_drain_budget", lambda: 1.0)
    calls = 0

    def _mono() -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls <= 2 else 10.0

    monkeypatch.setattr(pause, "time", SimpleNamespace(monotonic=_mono, sleep=lambda _s: None))
    monkeypatch.setattr(drain_report, "drain_progress_reporter", lambda *a, **kw: (lambda: None))
    monkeypatch.setattr("gateway.status.get_process_start_time", lambda p: 99 if p == reused_pid else 50)
    monkeypatch.setattr(record, "identity", lambda p: {"ct": "ct:99" if p == reused_pid else "ct:50"})
    monkeypatch.setattr(record, "record_pause", lambda *a, **kw: None)
    monkeypatch.setattr(record, "mark_stop_requested", lambda *a, **kw: None)
    monkeypatch.setattr(record, "mark_stop_sent", lambda *a, **kw: None)
    monkeypatch.setattr(record, "mark_waiting", lambda *a, **kw: None)
    monkeypatch.setattr(record, "sync", lambda _t: None)
    monkeypatch.setattr(gw, "probe_gateway_loop_liveness", lambda *a, **kw: "alive")
    monkeypatch.setattr(drain_report, "report_restart_left_pending", lambda *a, **kw: None)
    rolled_back: list[dict] = []
    monkeypatch.setattr(pause, "rollback_cancelled_pause", lambda t: rolled_back.append(json.loads(json.dumps(t))))

    refused = pause.pause_at_commit_point()
    assert refused and "retry" in refused.lower()
    assert len(rolled_back) == 1
    snap = rolled_back[0]
    assert [(u["pid"], u.get("ct")) for u in snap["unmapped"]] == [(reused_pid, 10), (iso2_pid, 50)]
    assert [(u["pid"], u.get("ct")) for u in snap["posix_units"]] == [(reused_pid, 10)]
    assert snap["unmapped_pids"] == [reused_pid, iso2_pid]
    assert snap["identities"][str(reused_pid)] == "ct:10"
    assert pause._LEFT_PENDING == {reused_pid: 99}

    # Control: legacy prior entries without _isolated_owner keep PID-wide removal; other PIDs stay.
    prior_legacy = {"pid": reused_pid, "ct": 10, "home": str(home_legacy)}
    current_legacy = {"pid": reused_pid, "ct": 99, "home": str(home_legacy)}
    unrelated = {"pid": 52999, "ct": 77, "home": str(home_iso2)}
    legacy_token = {
        **pause._empty_token(),
        "unmapped": [prior_legacy, current_legacy, unrelated],
        "posix_units": [{"pid": reused_pid, "ct": 10}],
        "unmapped_pids": [reused_pid, reused_pid, 52999],
    }
    pause._leave_running(legacy_token, [current_legacy])
    assert legacy_token["unmapped"] == [unrelated]
    assert legacy_token["posix_units"] == []
    assert legacy_token["unmapped_pids"] == [52999]


@pytest.mark.platforms("linux")
def test_a_checkout_that_is_not_whole_still_names_the_isolated_gateway_left_running(tmp_path, monkeypatch, capsys):
    """The tree gate ends the resume early. The gateway kept running through a listener-only update is
    not one of the stopped ones that notice describes, and no later launch reports it either."""
    from gateway.status import get_process_start_time
    from hermes_cli import update_cmd_windows as win, update_pause_record as record

    root = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".git" / "hermes-update-pull").write_text("pid\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(record, "install_root", lambda: root)
    kept = {"pid": os.getpid(), "ct": get_process_start_time(os.getpid()), "home": str(tmp_path / "w"), "profile": "work"}
    token = record.record_pause(
        {"platform": "posix", "resume_needed": True, "posix_units": [dict(_UNIT)], "unmapped": []}, None, [])
    token["kept_isolated_owners"] = [kept]

    win._resume_windows_gateways_after_update(token)

    out = capsys.readouterr().out
    assert "Paused gateway(s) left stopped" in out
    assert f"profile 'work' (gateway PID {os.getpid()})" in out and "mid-pull" in out.split("profile 'work'")[1]
    assert "hermes -p work gateway restart --listener-only" in out
    assert record.read()["token"]["posix_units"] == [_UNIT]


@pytest.mark.platforms("macos")
def test_a_launchd_job_restarted_in_another_domain_discharges_its_pause_record(
    monkeypatch,
):
    """A newer process for the label in another launchd domain already fulfilled the restart debt."""
    from hermes_cli import gateway
    from hermes_cli.update_cmd_posix_pause import resume_paused_set

    label = "ai.hermes.gateway-p2probe"
    job = {
        "kind": "launchd",
        "label": label,
        "domain": "user/501",
        "plist": "/tmp/gateway.plist",
        "pid": 42,
    }
    token = {
        "posix_units": [job],
        "unmapped": [],
        "resume_needed": True,
        "posix_stopped": True,
    }
    monkeypatch.setattr(
        gateway, "_launchd_print_service_pid",
        lambda domain, _label: (True, None if domain.startswith("gui/") else 84),
    )
    monkeypatch.setattr(
        gateway,
        "_launchctl_bootstrap",
        lambda *args, **kwargs: pytest.fail("bootstrapped a running job"),
    )
    monkeypatch.setattr(
        gateway.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("kickstarted a running job"),
    )

    resume_paused_set(token)

    assert token["posix_units"] == []
    assert token["resume_needed"] is False
    assert token["posix_stopped"] is False


@pytest.mark.platforms("macos")
def test_a_launchd_job_bootstraps_in_its_probed_domain(monkeypatch):
    """A stale recorded domain is replaced by the domain selected for the current launchd session."""
    from hermes_cli import gateway
    from hermes_cli.update_cmd_posix_pause import _start_job

    label = "ai.hermes.gateway-p2probe"
    job = {
        "kind": "launchd",
        "label": label,
        "domain": "user/501",
        "plist": "/tmp/gateway.plist",
        "pid": 42,
    }
    bootstrapped = []
    commands = []
    monkeypatch.setattr(
        gateway, "_locate_launchd_gateway_service", lambda _label: (None, None)
    )
    monkeypatch.setattr(
        gateway, "_probe_launchd_domain_for_label", lambda _label: "gui/501"
    )
    monkeypatch.setattr(gateway, "get_launchd_label", lambda: "another-label")
    monkeypatch.setattr(gateway, "refresh_launchd_plist_if_needed", lambda: False)
    monkeypatch.setattr(
        gateway,
        "_launchctl_bootstrap",
        lambda *args, **kwargs: bootstrapped.append(args),
    )
    monkeypatch.setattr(
        gateway, "_wait_for_launchd_service_pid", lambda *args, **kwargs: True
    )
    monkeypatch.setattr(
        gateway.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd)
    )

    _start_job(job)

    assert bootstrapped == [("gui/501", job["plist"], label)]
    assert commands == [["launchctl", "kickstart", f"gui/501/{label}"]]
    assert job["domain"] == "gui/501"
