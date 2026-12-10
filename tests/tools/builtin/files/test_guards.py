"""Behavior contracts and Hypothesis state machine for write guards, safety gates, and atomic writes."""

import json
import os
import stat
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from agent.file_safety import get_write_denied_error, is_write_approval_required
from terminal_backends.local import LocalEnvironment
from tools.builtin.files import guards as file_tools_write_guards, tool as file_tools
from tools.builtin.files.operations import ExecuteResult, ShellFileOperations
from tools.builtin.files.tool import patch_tool, read_file_tool, write_file_tool


def _j(raw: str) -> dict:
    return json.loads(raw)


def _bind_local(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))


class LiveWriteGuardMachine(RuleBasedStateMachine):
    """Drives real tmp_path reads, writes, patches, external edits, and sibling tasks."""

    tasks = st.sampled_from(["a", "b"])
    payloads = st.sampled_from(["alpha\nbeta\n", "gamma\ndelta\n", "one\ntwo\n"])

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root
        self.target = root / "state.txt"
        self.target.write_text("init\nline2\n", encoding="utf-8")
        self.disk_text = "init\nline2\n"
        self.baseline: dict[str, str | None] = {}
        self.kill_switch = False

    @rule(task=tasks)
    def read_full(self, task: str) -> None:
        from tools.builtin.files import tracking as file_tools_read_tracking
        file_tools_read_tracking.notify_other_tool_call(task)
        r = _j(read_file_tool(str(self.target), task_id=task))
        assert not r.get("error"), r
        self.baseline[task] = self.disk_text

    @rule(task=tasks)
    def read_partial(self, task: str) -> None:
        from tools.builtin.files import tracking as file_tools_read_tracking
        file_tools_read_tracking.notify_other_tool_call(task)
        r = _j(read_file_tool(str(self.target), offset=1, limit=1, task_id=task))
        assert not r.get("error"), r
        if self.baseline.get(task) != self.disk_text:
            self.baseline[task] = None

    @rule(content=payloads)
    def external_modify(self, content: str) -> None:
        self.target.write_text(content, encoding="utf-8")
        self.disk_text = content

    @rule(task=tasks, content=payloads)
    def write(self, task: str, content: str) -> None:
        before = self.target.read_text(encoding="utf-8")
        r = _j(write_file_tool(str(self.target), content, task_id=task))
        if self.kill_switch or self.baseline.get(task) == self.disk_text:
            assert not r.get("error"), r
            self.disk_text = content
            self.baseline[task] = content
            for other in list(self.baseline):
                if other != task:
                    self.baseline[other] = None
        else:
            assert r.get("error"), f"expected stale/unread refusal for task={task}"
            assert self.target.read_text(encoding="utf-8") == before

    @rule(enabled=st.booleans())
    def toggle_kill_switch(self, enabled: bool) -> None:
        self.kill_switch = enabled
        if enabled:
            os.environ["HERMES_DISABLE_FILE_STATE_GUARD"] = "1"
        else:
            os.environ.pop("HERMES_DISABLE_FILE_STATE_GUARD", None)

    @invariant()
    def disk_matches_model(self) -> None:
        assert self.target.read_text(encoding="utf-8") == self.disk_text


def test_live_write_guard_state_machine(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    monkeypatch.delenv("HERMES_DISABLE_FILE_STATE_GUARD", raising=False)
    from hypothesis.stateful import run_state_machine_as_test

    class _BoundMachine(LiveWriteGuardMachine):
        def __init__(self):
            from tools.builtin.files import state as file_state, tracking as file_tools_read_tracking
            file_tools_read_tracking.reset_file_dedup()
            file_state.get_ledger().forget_task("a")
            file_state.get_ledger().forget_task("b")
            os.environ.pop("HERMES_DISABLE_FILE_STATE_GUARD", None)
            super().__init__(tmp_path)

    try:
        run_state_machine_as_test(_BoundMachine, settings=settings(max_examples=8, stateful_step_count=12))
    finally:
        os.environ.pop("HERMES_DISABLE_FILE_STATE_GUARD", None)


def test_static_deny_safe_roots_and_profile_config_blocks(tmp_path, monkeypatch):
    home = tmp_path / "hermes-root"
    prof = home / "profiles" / "beta"
    prof.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(prof))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))

    # Hard-denied credentials & system paths; approval-required shell rc / ssh config.
    assert get_write_denied_error("/etc/shadow") is not None
    assert get_write_denied_error("~/.ssh/authorized_keys") is not None
    assert get_write_denied_error("~/.ssh/id_ed25519") is not None
    assert get_write_denied_error("~/.netrc") is not None
    assert get_write_denied_error("~/.aws/credentials") is not None
    assert get_write_denied_error("~/.ssh/config") is None
    assert is_write_approval_required("~/.ssh/config")
    assert get_write_denied_error("~/.bashrc") is None
    assert is_write_approval_required("~/.bashrc")

    # Profile-mode protections: root .env, mcp-tokens/, pairing/, and config.yaml hard-block.
    for denied in (
        home / ".env",
        prof / "mcp-tokens" / "tok.json",
        prof / "pairing" / "state.json",
    ):
        denied.parent.mkdir(parents=True, exist_ok=True)
        res = _j(write_file_tool(str(denied), "x\n", task_id="tden"))
        assert res.get("error"), f"expected denial for {denied}"

    cfg = prof / "config.yaml"
    cfg.write_text("model: test\n", encoding="utf-8")
    r_cfg = _j(write_file_tool(str(cfg), "model: hack\n", task_id="tden"))
    assert r_cfg.get("error") and "hermes config" in r_cfg["error"].lower()

    # HERMES_WRITE_SAFE_ROOT allows inside safe root, denies outside, never overrides static deny.
    safe_a = tmp_path / "safe-a"
    safe_b = tmp_path / "safe-b"
    safe_a.mkdir()
    safe_b.mkdir()
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", f"{safe_a}{os.pathsep}{safe_b}")
    assert not _j(write_file_tool(str(safe_a / "ok.txt"), "ok\n", task_id="tsafe")).get("error")
    assert _j(write_file_tool(str(tmp_path / "outside.txt"), "no\n", task_id="tsafe")).get("error")
    assert get_write_denied_error("/etc/shadow") is not None


def test_protected_instruction_files_gated_including_inside_hermes_home(tmp_path, monkeypatch):
    """Replays 69d90fb9be6: SOUL.md / AGENTS.md / cron scripts inside HERMES_HOME MUST prompt."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))

    # No human present -> fails closed on SOUL.md even inside HERMES_HOME and even under YOLO.
    monkeypatch.setenv("HERMES_YOLO", "1")
    soul = home / "SOUL.md"
    soul.write_text("original\n", encoding="utf-8")
    r_deny = _j(write_file_tool(str(soul), "hijack\n", task_id="tprot"))
    assert r_deny.get("error") and soul.read_text() == "original\n"

    # Interactive approval callback: deny blocks, approve_once allows once without stickiness.
    from tools.terminal_tool import set_approval_callback

    assert not _j(read_file_tool(str(soul), task_id="tprot")).get("error")
    calls = []

    def approve_once(command, description, **kw):
        calls.append((command, description))
        return "once" if len(calls) == 1 else "deny"

    set_approval_callback(approve_once)
    try:
        assert not _j(write_file_tool(str(soul), "legit\n", task_id="tprot")).get("error")
        assert soul.read_text() == "legit\n"
        # Second write prompts again (no session stickiness).
        assert _j(write_file_tool(str(soul), "second\n", task_id="tprot")).get("error")
        assert len(calls) == 2
    finally:
        set_approval_callback(None)

    # Symlink to protected file and multi-file V4A with one protected target block the whole patch.
    proj_agents = tmp_path / "AGENTS.md"
    proj_agents.write_text("# rules\n", encoding="utf-8")
    innocent = tmp_path / "innocent.txt"
    innocent.symlink_to(proj_agents)
    assert _j(write_file_tool(str(innocent), "bypass\n", task_id="tprot")).get("error")

    other = tmp_path / "normal.txt"
    other.write_text("keep\n", encoding="utf-8")
    multi = (
        "*** Begin Patch\n"
        f"*** Update File: {other}\n@@\n-keep\n+changed\n"
        f"*** Update File: {proj_agents}\n@@\n-# rules\n+# hacked\n"
        "*** End Patch\n"
    )
    assert _j(patch_tool(patch=multi, task_id="tprot")).get("error")
    assert other.read_text() == "keep\n" and proj_agents.read_text() == "# rules\n"

    # Regular file never prompts; ordinary file directly in HERMES_HOME (not instruction) not gated by this check.
    plain = tmp_path / "plain.txt"
    assert not _j(write_file_tool(str(plain), "fine\n", task_id="tprot")).get("error")


def test_binary_document_and_remote_binary_write_guards(tmp_path, monkeypatch):
    """Replays d17ff29f7d: existing remote binary refused via execution-target probe; probe failure fails closed."""
    _bind_local(monkeypatch, tmp_path)

    # Local opaque documents (.docx, .docm, .sqlite-wal) refused on write & patch; V4A delete not blocked by binary guard.
    for ext in (".docx", ".docm"):
        p = tmp_path / f"doc{ext}"
        p.write_bytes(b"PK\x03\x04fake")
        assert _j(write_file_tool(str(p), "text\n", task_id="tbin")).get("error")
        assert _j(patch_tool(path=str(p), old_string="PK", new_string="XX", task_id="tbin")).get("error")
        del_res = _j(patch_tool(patch=f"*** Begin Patch\n*** Delete File: {p}\n*** End Patch\n", task_id="tbin"))
        assert "binary document" not in (del_res.get("error") or "").lower()

    # Existing PDF refused; new PDF allowed; sqlite -wal sidecar refused.
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.7\n")
    assert _j(write_file_tool(str(pdf), "text\n", task_id="tbin")).get("error")
    new_pdf = tmp_path / "new.pdf"
    assert not _j(write_file_tool(str(new_pdf), "%PDF-1.7\n", task_id="tbin")).get("error")
    wal = tmp_path / "app.sqlite-wal"
    wal.write_bytes(b"\x00" * 16)
    assert _j(write_file_tool(str(wal), "text\n", task_id="tbin")).get("error")

    # Remote backend: existing remote PDF refused even though path does not exist on controller host!
    class _RemoteEnv:
        is_local = False
        uses_host_filesystem = False
        cwd = "/remote"

        def __init__(self, mode: str):
            self.mode = mode
            self.wrote = False

        def execute(self, cmd, **kw):
            if self.mode == "probe_fail":
                return {"output": "connection lost", "returncode": 255}
            if "test -f" in cmd or "stat" in cmd or "EXISTS" in cmd or "[ -f" in cmd or "[ -e" in cmd:
                return {"output": "regular\n", "returncode": 0}
            self.wrote = True
            return {"output": "", "returncode": 0}

    for mode in ("exists", "probe_fail"):
        renv = _RemoteEnv(mode)
        rops = ShellFileOperations(renv, cwd="/remote")
        with patch.object(file_tools, "_get_file_ops", return_value=rops):
            res = _j(write_file_tool("/remote/only-on-remote.pdf", "overwrite\n", task_id=f"trem-{mode}"))
            assert res.get("error"), f"expected remote binary guard refusal in mode={mode}"
            assert not renv.wrote


def test_atomic_write_surrogates_eol_bom_verification_and_input_validation(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))

    # Overwrite changes inode (atomic rename), preserves mode, preserves CRLF & BOM, verifies hash.
    f = tmp_path / "eol.txt"
    f.write_bytes(b"\xef\xbb\xbfline1\r\nline2\r\n")
    f.chmod(0o640)
    ino_before = f.stat().st_ino
    w = ops.write_file(str(f), "line1\nline3\n")
    assert not w.error and w.verified is True
    assert f.stat().st_ino != ino_before
    assert stat.S_IMODE(f.stat().st_mode) == 0o640
    assert f.read_bytes() == b"\xef\xbb\xbfline1\r\nline3\r\n"

    # Surrogateescape bytes roundtrip cleanly; unencodable lone surrogate rejected without touching target.
    sur = tmp_path / "sur.txt"
    sur.write_bytes(b"ok\n\x80\xff\n")
    raw = ops.read_file_raw(str(sur))
    assert raw.error is None
    assert not ops.write_file(str(sur), raw.content).error
    assert sur.read_bytes() == b"ok\n\x80\xff\n"

    bad_sur = ops.write_file(str(sur), "bad \ud800 surrogate\n")
    assert bad_sur.error and sur.read_bytes() == b"ok\n\x80\xff\n"

    # Write verification detects silent hash mismatch.
    with patch.object(ops, "_atomic_write", return_value=ExecuteResult(stdout="", exit_code=0)):
        mis = ops.write_file(str(f), "different\n")
        assert mis.error

    # Rewrite hint fires when rewriting a large file with small diff.
    big = tmp_path / "large.py"
    big_lines = [f"x_{i} = '{'a' * 40}'\n" for i in range(800)]
    big.write_text("".join(big_lines), encoding="utf-8")
    assert not _j(read_file_tool(str(big), task_id="thint")).get("error")
    big_lines[400] = "x_400 = 'edited'\n"
    r_hint = _j(write_file_tool(str(big), "".join(big_lines), task_id="thint"))
    assert not r_hint.get("error") and r_hint.get("hint")

    # Input validation: line-numbered content, missing/non-string content or path, internal status text.
    assert _j(write_file_tool(str(tmp_path / "ln.txt"), "1|hello\n2|world\n", task_id="tval")).get("error")
    assert _j(write_file_tool(str(tmp_path / "empty.txt"), "", task_id="tval")).get("error") is None
    assert _j(write_file_tool("", "abc", task_id="tval")).get("error")


@pytest.mark.platforms("linux")
def test_linux_pseudo_file_and_dev_shm_symlink_write_guards(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    from tools.builtin.files.guards import _check_sensitive_path

    assert _check_sensitive_path("/etc/hosts") is not None
    assert _check_sensitive_path("/boot/grub.cfg") is not None
    assert get_write_denied_error("/proc/self/mem") is not None

    # Symlink to /dev/null refused before backend I/O.
    dev_link = tmp_path / "to_null"
    dev_link.symlink_to("/dev/null")
    assert _j(write_file_tool(str(dev_link), "x\n", task_id="tlin")).get("error")
    assert _j(patch_tool(path=str(dev_link), old_string="a", new_string="b", task_id="tlin")).get("error")
