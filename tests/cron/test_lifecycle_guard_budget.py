"""Whole-walk work budget for the gateway lifecycle guard (#78398).

The per-file byte cap and recursion depth bound one read, not the walk. These
tests pin the shared budget that bounds the whole referenced-script walk and
is charged *before* any text reaches ``shlex``.

Budget constants are monkeypatched to tiny values so the tests are fast and
deterministic; ``_LifecycleScanBudget`` reads them at construction time.
"""

from __future__ import annotations

import pytest
import shlex
from pathlib import Path
from types import SimpleNamespace

from cron import lifecycle_guard

guard = lifecycle_guard.contains_gateway_lifecycle_command_or_referenced_script


def _explode(*_args, **_kwargs):
    raise AssertionError("over-budget text reached shlex")


# --- root command (depth 0) -----------------------------------------------


def test_root_byte_limit_allows_exact_and_rejects_plus_one(monkeypatch):
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_BYTES", 8)
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_LINE_BYTES", 8)

    assert guard("x" * 8) is False

    monkeypatch.setattr(lifecycle_guard.shlex, "shlex", _explode)
    assert guard("x" * 9) is True


def test_root_line_limit_allows_exact_and_rejects_plus_one(monkeypatch):
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_LINES", 2)

    assert guard("one\ntwo") is False
    assert guard("one\ntwo\nthree") is True


def test_single_giant_line_rejected_before_shlex(monkeypatch):
    """One enormous token is the quadratic shlex case."""
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_LINE_BYTES", 8)
    monkeypatch.setattr(lifecycle_guard.shlex, "shlex", _explode)

    assert guard("xxxxxxxxx\necho ok") is True


def test_root_budget_counts_utf8_bytes(monkeypatch):
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_BYTES", 4)
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_LINE_BYTES", 4)

    assert guard("éé") is False
    assert guard("ééé") is True




def test_lifecycle_scan_root_within_budget_is_not_a_verdict(monkeypatch):
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_BYTES", 8)
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_LINE_BYTES", 8)

    assert lifecycle_guard.lifecycle_scan_root_within_budget("x" * 8) is True
    assert lifecycle_guard.lifecycle_scan_root_within_budget("x" * 9) is False


# --- referenced-script walk ------------------------------------------------


def test_unique_path_budget_bounds_reads_and_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_PATHS", 2)
    for i in range(3):
        (tmp_path / f"s{i}.sh").write_text("echo ok\n", encoding="utf-8")

    two = " && ".join(f"bash {shlex.quote(str(tmp_path / f's{i}.sh'))}" for i in range(2))
    three = " && ".join(f"bash {shlex.quote(str(tmp_path / f's{i}.sh'))}" for i in range(3))

    assert guard(two) is False
    assert guard(three) is True


def test_repeated_path_does_not_spend_unique_path_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_PATHS", 1)
    script = tmp_path / "s.sh"
    script.write_text("echo ok\n", encoding="utf-8")

    assert guard(f"bash {shlex.quote(str(script))} && bash {shlex.quote(str(script))} && sh {shlex.quote(str(script))}") is False


def test_remote_read_budget_charged_before_remote_read(monkeypatch):
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_REMOTE_READS", 1)
    reads: list[str] = []

    def remote(path: str):
        reads.append(path)
        return "echo ok\n"

    assert (
        guard(
            "bash /remote/a.sh && bash /remote/b.sh",
            read_remote_script=remote,
        )
        is True
    )
    assert [Path(p) for p in reads] == [Path("/remote/a.sh").resolve()]


def test_cumulative_text_budget_bounds_recursive_scan(monkeypatch, tmp_path):
    """Two scripts individually under the per-file cap exceed the walk cap.

    Relative references keep the root command short so the budget arithmetic
    is about the scripts, not the tmp_path length."""
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_BYTES", 48)
    (tmp_path / "a.sh").write_text("echo " + "a" * 10 + "\n", encoding="utf-8")  # 16
    (tmp_path / "b.sh").write_text("echo " + "b" * 10 + "\n", encoding="utf-8")  # 16
    cwd = str(tmp_path)

    # 9 (root) + 16 fits in 48; 19 (root) + 16 + 16 does not → fail closed.
    assert guard("bash a.sh", cwd=cwd) is False
    assert guard("bash a.sh;bash b.sh", cwd=cwd) is True




def test_remote_script_sanitizer_honours_remaining_budget():
    text, unsafe = lifecycle_guard._sanitize_remote_script_text(
        "echo ok\n", max_bytes=4
    )
    assert (text, unsafe) == (None, True)
    text, unsafe = lifecycle_guard._sanitize_remote_script_text(
        "echo ok\n", max_bytes=8
    )
    assert (text, unsafe) == ("echo ok\n", False)


def test_line_budget_fails_closed_before_tokenizing_every_line(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_LINES", 4)
    script = tmp_path / "many.sh"
    script.write_text("echo ok\n" * 10, encoding="utf-8")

    lexers = 0
    real_shlex = lifecycle_guard.shlex.shlex

    def counting(*args, **kwargs):
        nonlocal lexers
        lexers += 1
        return real_shlex(*args, **kwargs)

    # Patch only the guard's own `shlex`, so the count covers the guard's tokenizing and nothing else.
    monkeypatch.setattr(lifecycle_guard, "shlex", SimpleNamespace(shlex=counting))
    root = f"bash {shlex.quote(str(script))}"
    assert guard(root) is True
    # Only the one-line root was tokenized (a handful of lexers across the
    # direct scans); the 10-line script never was.
    assert 0 < lexers < 10


# --- scheduler entry point --------------------------------------------------


def test_check_gateway_lifecycle_shell_script_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_BYTES", 8)
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_LINE_BYTES", 8)
    script = tmp_path / "long-line.sh"

    script.write_text("x" * 7, encoding="utf-8")
    lifecycle_guard.check_gateway_lifecycle("", str(script))

    script.write_text("x" * 9, encoding="utf-8")
    with pytest.raises(lifecycle_guard.GatewayLifecycleBlocked):
        lifecycle_guard.check_gateway_lifecycle("", str(script))


def test_check_gateway_lifecycle_python_path_charges_masker(monkeypatch, tmp_path):
    """The .py branch's data-exemption masker tokenizes too, so it is budgeted
    and fails closed before shlex on an over-budget line."""
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_LINE_BYTES", 16)

    small = tmp_path / "small.py"
    small.write_text("x = 1\n", encoding="utf-8")
    lifecycle_guard.check_gateway_lifecycle("run report", str(small))

    monkeypatch.setattr(lifecycle_guard, "shlex", SimpleNamespace(shlex=_explode))
    long_line = tmp_path / "long.py"
    long_line.write_text("x = 1\n" + "y" * 40 + "\n", encoding="utf-8")
    with pytest.raises(lifecycle_guard.GatewayLifecycleBlocked):
        lifecycle_guard.check_gateway_lifecycle("run report", str(long_line))


# --- no regression on realistic benign graphs ------------------------------


def test_default_budget_admits_a_wide_benign_wrapper_graph(tmp_path):
    """Issue #78398's shape: one wrapper invoking 200 small legitimate scripts
    must still be allowed under the DEFAULT limits (an earlier fail-closed
    attempt with a 64-path cap blocked exactly this)."""
    children = []
    for i in range(200):
        child = tmp_path / f"c{i}.sh"
        child.write_text("echo step && ls -la /tmp\n" * 20, encoding="utf-8")
        children.append(child)
    hub = tmp_path / "hub.sh"
    hub.write_text("".join(f"bash {shlex.quote(str(c))}\n" for c in children), encoding="utf-8")

    assert guard(f"bash {shlex.quote(str(hub))}") is False

    # ...and a lifecycle command hidden behind the 200 benign scripts is still
    # found: the budget bounds work, it does not stop the walk early.
    evil = tmp_path / "evil.sh"
    evil.write_text("hermes gateway restart\n", encoding="utf-8")
    hub.write_text(hub.read_text() + f"bash {shlex.quote(str(evil))}\n", encoding="utf-8")
    assert guard(f"bash {shlex.quote(str(hub))}") is True


# --- 2026-12-18: data-file references and the remote-read budget -----------
#
# host-hygiene-check.sh (300 KB) expanded 133 path candidates — nearly all quoted-message
# fragments such as ``faults+=("PROBLEM ... /...")`` that split into a fake "executed" token —
# and exhausted the old 64-read cap on every supervisor tick, so the command could never be
# scanned to a verdict. Two changes: non-script data files (.log .csv .json .md .txt .state
# .lock) no longer spend the remote-read budget (they are still read and scanned), and the cap
# is now 256.

from cron import lifecycle_guard as _lg


def _remote_wrapper(files: dict[str, str]):
    """A read_remote_script callback serving *files*, recording every path requested."""
    reads: list[str] = []

    def remote(path: str):
        reads.append(str(path))
        return files.get(str(path))

    return remote, reads


def test_remote_wrapper_referencing_100_data_files_is_allowed():
    """Fixture (a): one wrapper naming 100 small .log data files is ALLOWED."""
    data_names = [f"/remote/data/f{i}.log" for i in range(100)]
    hub = "/remote/hub.sh"
    files = {hub: "".join(f"{name}\n" for name in data_names)}
    files.update({name: "row 1,ok\n" for name in data_names})
    remote, reads = _remote_wrapper(files)

    unsafe, refusal = _lg.scan_gateway_lifecycle(f"bash {hub}", read_remote_script=remote)
    assert (unsafe, refusal) == (False, None)
    assert len([r for r in reads if r.endswith(".log")]) == 100  # every data ref really was read


def test_data_file_reference_content_is_still_scanned():
    """The exemption is about the budget only: a data-suffixed file that runs a lifecycle command
    is still read and blocks."""
    files = {
        "/remote/hub.sh": "/remote/notes.txt\n",
        "/remote/notes.txt": "hermes gateway restart\n",
    }
    remote, reads = _remote_wrapper(files)

    unsafe, refusal = _lg.scan_gateway_lifecycle("bash /remote/hub.sh", read_remote_script=remote)
    assert unsafe is True and refusal is None
    assert "/remote/notes.txt" in reads


def test_remote_wrapper_data_files_plus_hidden_lifecycle_script_is_blocked():
    """Fixture (b): the same 100-data-file graph plus one .sh at depth 2 containing a lifecycle
    command is BLOCKED."""
    data_names = [f"/remote/data/f{i}.log" for i in range(100)]
    hub = "/remote/hub.sh"
    evil = "/remote/deep/restart.sh"
    files = {hub: "".join(f"{name}\n" for name in data_names) + f"bash {evil}\n"}
    files.update({name: "row 1,ok\n" for name in data_names})
    files[evil] = "systemctl --user restart hermes-gateway\n"
    remote, reads = _remote_wrapper(files)

    unsafe, refusal = _lg.scan_gateway_lifecycle(f"bash {hub}", read_remote_script=remote)
    assert unsafe is True
    assert refusal is None  # a real lifecycle verdict, not a budget refusal
    assert reads[-1] == evil


def test_graph_exceeding_the_remote_read_budget_still_fails_closed():
    """Fixture (c): a graph that exceeds the (new) 256-read cap fails closed with the SAME
    refusal message."""
    hub = "/remote/hub.sh"
    files = {hub: "".join(f"/remote/s{i}.sh\n" for i in range(300))}
    files.update({f"/remote/s{i}.sh": "echo ok\n" for i in range(300)})
    remote, reads = _remote_wrapper(files)

    unsafe, refusal = _lg.scan_gateway_lifecycle(f"bash {hub}", read_remote_script=remote)
    assert unsafe is True
    assert refusal == "the scan budget was exhausted (remote reads at depth 1)"
    assert len(reads) == _lg._MAX_LIFECYCLE_SCAN_REMOTE_READS  # 1 hub + 255 children


def test_measured_hygiene_shape_quoted_message_fragments_is_allowed():
    """The measured 2026-12-18 shape: array-append messages containing a slash split into fake
    'executed' path candidates. 150 of them must not fail the walk closed at the default cap."""
    lines = [f'faults+=("PROBLEM thing {i}: see /var/log/x{i} or $WS/y{i}")' for i in range(150)]
    files = {"/remote/hygiene.sh": "\n".join(lines) + "\necho ok\n"}
    remote, reads = _remote_wrapper(files)

    unsafe, refusal = _lg.scan_gateway_lifecycle("bash /remote/hygiene.sh", read_remote_script=remote)
    assert (unsafe, refusal) == (False, None)
    assert len(reads) > 100


def test_more_data_file_refs_than_the_remote_cap_are_allowed():
    """The data-file exemption is what admits this shape: 300 .log refs exceed the 256 remote-read
    cap, so without the exemption the walk would fail closed on the 257th."""
    data_names = [f"/remote/data/f{i}.log" for i in range(300)]
    hub = "/remote/hub.sh"
    files = {hub: "".join(f"{name}\n" for name in data_names)}
    files.update({name: "row 1,ok\n" for name in data_names})
    remote, reads = _remote_wrapper(files)

    unsafe, refusal = _lg.scan_gateway_lifecycle(f"bash {hub}", read_remote_script=remote)
    assert (unsafe, refusal) == (False, None)
    assert len(reads) == 301
