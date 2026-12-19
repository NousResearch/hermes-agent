"""#168505: browser_exec setup / CDP handshake must fail closed before the 420s outer tool deadline.

Session routing (real-profile launch, packaged Chromium) sits outside the CLI's timeout_s. A wedged
handshake used to ignore timeout_s and burn the agent's concurrent-tool ceiling. These contracts pin
the setup wall, the readiness probe, and the deadline floor that keeps a long timeout_s from being
cut short at 420s once setup is bounded.
"""
import json
import threading
import time

import tools.browser_use_cli as bu_cli


class TestBrowserExecSetupDeadline:
    def test_deadline_floor_covers_setup_plus_timeout_s(self):
        assert bu_cli._browser_exec_deadline_floor({"timeout_s": 30}) == 30 + bu_cli._SETUP_BUDGET_S
        assert bu_cli._browser_exec_deadline_floor({}) == bu_cli._DEFAULT_TIMEOUT_S + bu_cli._SETUP_BUDGET_S

    def test_call_with_deadline_fails_closed_when_fn_wedges(self):
        stuck = threading.Event()
        try:
            result, err = bu_cli._call_with_deadline(stuck.wait, 0.35, "Browser session / CDP setup")
            assert result is None
            assert err is not None
            assert "did not finish within" in err
        finally:
            stuck.set()

    def test_call_with_deadline_returns_worker_result(self):
        result, err = bu_cli._call_with_deadline(lambda: {"ok": True}, 2.0, "Browser session / CDP setup")
        assert err is None and result == {"ok": True}

    def test_ensure_cdp_ready_fails_when_loopback_never_answers(self):
        # Port 1 is unprivileged and almost never a DevTools listener on the test host.
        err = bu_cli._ensure_cdp_ready({"BU_CDP_URL": "http://127.0.0.1:1"}, wait_s=0.4)
        assert err is not None
        assert "did not become ready" in err
        assert "420s" in err

    def test_ensure_cdp_ready_skips_non_loopback(self):
        assert bu_cli._ensure_cdp_ready({"BU_CDP_WS": "wss://cloud.example/cdp"}, wait_s=0.4) is None

    def test_browser_exec_setup_wall_beats_a_wedged_route(self, tmp_path, monkeypatch):
        """timeout_s must not be ignored: a wedged route returns under the setup budget, not 420s."""
        stuck = threading.Event()
        cli = tmp_path / "browser-use"
        cli.write_text("#!/bin/sh\ncat >/dev/null\necho ok\n", encoding="utf-8")
        cli.chmod(0o755)
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: [str(cli)])
        monkeypatch.setattr(bu_cli, "_SETUP_BUDGET_S", 0.4)
        monkeypatch.setattr(
            bu_cli, "_route_exec_current",
            lambda *a, **k: (stuck.wait() or None, "never", False, 0),
        )
        started = time.monotonic()
        try:
            result = json.loads(bu_cli.browser_exec("print(1)", timeout_s=5))
        finally:
            stuck.set()
        assert "error" in result
        assert "Browser session / CDP setup" in result["error"]
        assert time.monotonic() - started < 3.0
