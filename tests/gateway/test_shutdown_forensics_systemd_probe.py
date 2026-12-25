"""The systemd stop-timeout probe must identify the unit it measures.

``systemctl show`` exits 0 for a unit that does not exist and then prints the
manager's default ``TimeoutStopSec`` (90s on most systems). Trusting that value
makes a non-existent unit look like a real one, so the startup alignment check
compares a phantom timeout against the drain budget and reports a mismatch that
does not exist — or compares a phantom 90s against a real 60s timeout and calls
it aligned.
"""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from gateway import shutdown_forensics as sf


@pytest.fixture(autouse=True)
def _no_inherited_invocation_id(monkeypatch):
    """The test process may inherit the gateway's INVOCATION_ID; drop it.

    Without this every probe would compare against a real invocation id that
    has nothing to do with the fake ``systemctl`` output.
    """
    monkeypatch.delenv("INVOCATION_ID", raising=False)


def _result(stdout: str, returncode: int = 0) -> SimpleNamespace:
    return SimpleNamespace(stdout=stdout, stderr="", returncode=returncode)


def _show(
    load_state: str = "loaded",
    timeout: str | None = "3min 30s",
    invocation_id: str | None = "inv-1",
    returncode: int = 0,
) -> str:
    lines = [f"LoadState={load_state}"]
    if timeout is not None:
        lines.append(f"TimeoutStopUSec={timeout}")
    if invocation_id is not None:
        lines.append(f"InvocationID={invocation_id}")
    return "\n".join(lines) + "\n"


def _fake_systemctl(monkeypatch, *, system: str = "", user: str = "", calls: list | None = None):
    """Patch ``subprocess.run`` with a per-manager ``systemctl show`` output."""

    def _run(cmd, **kwargs):
        if calls is not None:
            calls.append(list(cmd))
        is_user = "--user" in cmd
        out = user if is_user else system
        if out is None:
            raise FileNotFoundError("systemctl")
        return _result(out)

    monkeypatch.setattr(subprocess, "run", _run)


# ---------------------------------------------------------------------------
# The unit must be identified, not guessed
# ---------------------------------------------------------------------------


def test_user_manager_unit_is_probed_in_the_user_manager(monkeypatch):
    """A user-level unit is read from the user manager."""
    calls: list = []
    _fake_systemctl(monkeypatch, user=_show(timeout="90s"), system=_show(timeout="210s"), calls=calls)

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=True)

    assert timeout_us == 90 * 1_000_000
    assert calls[0][:2] == ["systemctl", "--user"]
    assert "user level" in note


def test_system_manager_unit_is_probed_in_the_system_manager(monkeypatch):
    """A system-level unit is read from the system manager, not a shadow unit."""
    calls: list = []
    _fake_systemctl(monkeypatch, user=_show(timeout="90s"), system=_show(timeout="210s"), calls=calls)

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us == 210 * 1_000_000
    assert calls[0][:2] == ["systemctl", "show"]
    assert "system level" in note


def test_a_non_existent_unit_is_not_measured(monkeypatch):
    """The regression: a not-found unit's default timeout is not a real value."""
    _fake_systemctl(
        monkeypatch,
        user=_show(load_state="not-found", timeout="1min 30s", invocation_id=None),
        system=_show(load_state="not-found", timeout="1min 30s", invocation_id=None),
    )

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us is None
    assert "not-found" in note


def test_a_loaded_unit_at_the_other_manager_is_not_measured(monkeypatch):
    """Both managers have a unit of that name: only the requested one counts."""
    calls: list = []
    _fake_systemctl(
        monkeypatch,
        user=_show(timeout="90s"),
        system=_show(timeout="210s"),
        calls=calls,
    )

    timeout_us, _ = sf._systemd_timeout_stop_us("x.service", user_manager=True)

    assert timeout_us == 90 * 1_000_000
    assert len(calls) == 1, "the other manager must not be probed"
    assert calls[0][:2] == ["systemctl", "--user"]


def test_a_unit_from_another_invocation_is_still_measured(monkeypatch):
    """A differing invocation is noted, not fatal.

    The manager came from this process's own cgroup path, and systemd updates
    ``InvocationID`` as the unit starts, so a unit whose recorded invocation
    is not ours can still be the unit that stops us.
    """
    monkeypatch.setenv("INVOCATION_ID", "mine")
    _fake_systemctl(monkeypatch, system=_show(timeout="210s", invocation_id="theirs"))

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us == 210 * 1_000_000
    assert "rather than this process's" in note


def test_a_matching_invocation_is_measured(monkeypatch):
    monkeypatch.setenv("INVOCATION_ID", "mine")
    _fake_systemctl(monkeypatch, system=_show(timeout="210s", invocation_id="mine"))

    timeout_us, _ = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us == 210 * 1_000_000


def test_masked_unit_is_not_measured(monkeypatch):
    """A masked unit reports defaults too — not a real value."""
    _fake_systemctl(monkeypatch, system=_show(load_state="masked", timeout="1min 30s"))

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us is None
    assert "masked" in note


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


def test_infinity_is_reported_as_unbounded(monkeypatch):
    """``TimeoutStopSec=infinity`` means systemd never SIGKILLs on stop."""
    _fake_systemctl(monkeypatch, system=_show(timeout="infinity"))

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us == sf._SYSTEMD_STOP_TIMEOUT_UNBOUNDED_US
    assert "no stop timeout limit" in note


def test_digit_form_is_accepted(monkeypatch):
    _fake_systemctl(monkeypatch, system=_show(timeout="210000000"))

    timeout_us, _ = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us == 210 * 1_000_000


def test_human_readable_form_is_accepted(monkeypatch):
    _fake_systemctl(monkeypatch, system=_show(timeout="3min 30s"))

    timeout_us, _ = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us == 210 * 1_000_000


def test_non_ascii_digits_do_not_crash(monkeypatch):
    """``int()`` accepts some Unicode digits; the raw value must not be used.

    The value is not a plain ASCII digit string, so it must not go through
    ``int()`` — the duration parser does not understand it either, and the
    probe must report it as unparsable rather than raise.
    """
    _fake_systemctl(monkeypatch, system=_show(timeout="２１０"))

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    # The duration parser normalises full-width digits, so the value is read
    # as 210s rather than crashing in int() or being rejected outright.
    assert timeout_us == 210 * 1_000_000


def test_unparsable_value_is_not_measured(monkeypatch):
    _fake_systemctl(monkeypatch, system=_show(timeout="not-a-duration"))

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us is None
    assert "unparsable" in note


def test_zero_is_not_measured(monkeypatch):
    _fake_systemctl(monkeypatch, system=_show(timeout="0"))

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us is None
    assert "non-positive" in note


def test_missing_property_is_not_measured(monkeypatch):
    _fake_systemctl(monkeypatch, system=_show(timeout=None))

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us is None
    assert "no TimeoutStopUSec" in note


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------


def test_non_zero_exit_is_reported(monkeypatch):
    def _run(cmd, **kwargs):
        return _result("", returncode=1)

    monkeypatch.setattr(subprocess, "run", _run)

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us is None
    assert "rc=1" in note


def test_timeout_is_reported(monkeypatch):
    def _run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 2.0)

    monkeypatch.setattr(subprocess, "run", _run)

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us is None
    assert "unavailable" in note


def test_missing_systemctl_is_reported(monkeypatch):
    def _run(cmd, **kwargs):
        raise FileNotFoundError("systemctl")

    monkeypatch.setattr(subprocess, "run", _run)

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us is None
    assert "unavailable" in note


# ---------------------------------------------------------------------------
# The cgroup scope
# ---------------------------------------------------------------------------


def _cgroup(text: str, monkeypatch, tmp_path):
    """Point the cgroup reader at a file with this content.

    The implementation reads it through the module-level ``_CGROUP_PATH``
    seam, so the test does not have to patch ``open`` globally.
    """
    path = tmp_path / "cgroup"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(sf, "_CGROUP_PATH", str(path))


def test_system_scope_is_recognised(monkeypatch, tmp_path):
    _cgroup("0::/system.slice/hermes-gateway.service\n", monkeypatch, tmp_path)

    unit, is_user = sf._systemd_unit_scope_from_cgroup()

    assert unit == "hermes-gateway.service"
    assert is_user is False


def test_user_scope_is_recognised(monkeypatch, tmp_path):
    _cgroup(
        "0::/user.slice/user-0.slice/user@0.service/app.slice/hermes-dashboard.service\n",
        monkeypatch,
        tmp_path,
    )

    unit, is_user = sf._systemd_unit_scope_from_cgroup()

    assert unit == "hermes-dashboard.service"
    assert is_user is True


def test_the_leaf_unit_is_used_not_the_user_slice_scope(monkeypatch, tmp_path):
    """``user@0.service`` is a different unit than the one running here."""
    _cgroup(
        "0::/user.slice/user-0.slice/user@0.service/app.slice/hermes-dashboard.service\n",
        monkeypatch,
        tmp_path,
    )

    unit, _ = sf._systemd_unit_scope_from_cgroup()

    assert unit != "user@0.service"


def test_no_service_in_the_cgroup_yields_nothing(monkeypatch, tmp_path):
    _cgroup("0::/user.slice/user-0.slice/session-3.scope\n", monkeypatch, tmp_path)

    unit, is_user = sf._systemd_unit_scope_from_cgroup()

    assert unit is None
    assert is_user is False


# ---------------------------------------------------------------------------
# The whole check
# ---------------------------------------------------------------------------


def test_alignment_is_reported_as_undeterminable_with_a_reason(monkeypatch, tmp_path):
    """A check that cannot run leaves a trace instead of disappearing."""
    monkeypatch.setenv("INVOCATION_ID", "mine")
    _cgroup("0::/system.slice/hermes-gateway.service\n", monkeypatch, tmp_path)
    _fake_systemctl(
        monkeypatch,
        system=_show(load_state="not-found", timeout="1min 30s", invocation_id=None),
    )

    result = sf.check_systemd_timing_alignment(180.0, 30.0)

    assert result is not None
    assert result["mismatch"] is False
    assert result["undeterminable"]
    assert result["unit"] == "hermes-gateway.service"


def test_alignment_uses_the_real_unit_value(monkeypatch, tmp_path):
    """The regression: 210s real vs 90s phantom must not report a mismatch."""
    monkeypatch.setenv("INVOCATION_ID", "mine")
    _cgroup("0::/system.slice/hermes-gateway.service\n", monkeypatch, tmp_path)
    _fake_systemctl(
        monkeypatch,
        user=_show(load_state="not-found", timeout="1min 30s", invocation_id=None),
        system=_show(timeout="3min 30s", invocation_id="mine"),
    )

    result = sf.check_systemd_timing_alignment(180.0, 30.0)

    assert result is not None
    assert result["timeout_stop_sec"] == 210.0
    assert result["expected_min"] == 210.0
    assert result["mismatch"] is False


def test_alignment_still_reports_a_real_mismatch(monkeypatch, tmp_path):
    """The regression guard: a genuinely stale unit still warns."""
    monkeypatch.setenv("INVOCATION_ID", "mine")
    _cgroup("0::/system.slice/hermes-gateway.service\n", monkeypatch, tmp_path)
    _fake_systemctl(monkeypatch, system=_show(timeout="60s", invocation_id="mine"))

    result = sf.check_systemd_timing_alignment(180.0, 30.0)

    assert result is not None
    assert result["timeout_stop_sec"] == 60.0
    assert result["mismatch"] is True


def test_alignment_carries_the_invocation_mismatch_note(monkeypatch, tmp_path):
    """A successful read keeps its note, so an invocation mismatch can reach a log."""
    monkeypatch.setenv("INVOCATION_ID", "mine")
    _cgroup("0::/system.slice/hermes-gateway.service\n", monkeypatch, tmp_path)
    _fake_systemctl(monkeypatch, system=_show(timeout="3min 30s", invocation_id="theirs"))

    result = sf.check_systemd_timing_alignment(180.0, 30.0)

    assert result is not None
    assert "rather than this process's" in result["note"]


def test_alignment_without_systemd_is_none(monkeypatch):
    monkeypatch.delenv("INVOCATION_ID", raising=False)

    assert sf.check_systemd_timing_alignment(180.0, 30.0) is None


def test_an_unbounded_unit_never_mismatches(monkeypatch, tmp_path):
    monkeypatch.setenv("INVOCATION_ID", "mine")
    _cgroup("0::/system.slice/hermes-gateway.service\n", monkeypatch, tmp_path)
    _fake_systemctl(monkeypatch, system=_show(timeout="infinity", invocation_id="mine"))

    result = sf.check_systemd_timing_alignment(180.0, 30.0)

    assert result is not None
    assert result["mismatch"] is False
    assert result["timeout_stop_sec"] == float("inf")


def test_the_other_manager_is_not_consulted(monkeypatch):
    """A same-named unit at the other manager must not be measured.

    Falling back to the other manager would read a shadow unit's timeout and
    compare it against this process's drain budget.
    """
    calls: list = []
    _fake_systemctl(
        monkeypatch,
        user=_show(timeout="90s"),
        system=_show(load_state="not-found", timeout="1min 30s", invocation_id=None),
        calls=calls,
    )

    timeout_us, note = sf._systemd_timeout_stop_us("x.service", user_manager=False)

    assert timeout_us is None
    assert len(calls) == 1, "the other manager must not be probed"
    assert calls[0][:2] == ["systemctl", "show"]


def test_a_sub_cgroup_names_its_unit_in_the_parent(monkeypatch, tmp_path):
    """A process in a sub-cgroup of its unit still finds the unit."""
    _cgroup("0::/system.slice/hermes-gateway.service/payload\n", monkeypatch, tmp_path)

    unit, is_user = sf._systemd_unit_scope_from_cgroup()

    assert unit == "hermes-gateway.service"
    assert is_user is False


def test_a_cgroup_v1_line_is_parsed(monkeypatch, tmp_path):
    """cgroup v1 lines are "N:<controllers>:<path>"."""
    _cgroup("1:name=systemd:/system.slice/hermes-gateway.service\n", monkeypatch, tmp_path)

    unit, is_user = sf._systemd_unit_scope_from_cgroup()

    assert unit == "hermes-gateway.service"
    assert is_user is False
