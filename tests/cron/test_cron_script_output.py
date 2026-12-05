"""Tests for bounded capture of both cron script pipes.

All child processes run the Python interpreter on strictly synthetic bytes.
No real credentials, private paths or external commands are used.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import time
import unittest

from cron import script_output


def _data_child_code(stdout_data: bytes = b"", stderr_data: bytes = b"") -> str:
    """Build child source that writes the synthetic payloads to fd 1 and 2."""
    return (
        "import os\n"
        "def _write(fd, data):\n"
        "    view = memoryview(data)\n"
        "    while view:\n"
        "        written = os.write(fd, view)\n"
        "        view = view[written:]\n"
        f"_write(1, {stdout_data!r})\n"
        f"_write(2, {stderr_data!r})\n"
    )


def _spawn(code: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _make_terminator(calls: list):
    def terminate(proc: subprocess.Popen) -> None:
        calls.append(proc)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    return terminate


class CaptureTests(unittest.TestCase):
    def _capture(self, stdout_data=b"", stderr_data=b"", limit=1024, spool_limit=0, timeout=10):
        proc = _spawn(_data_child_code(stdout_data, stderr_data))
        terminations = []
        try:
            streams = script_output.capture_script_output(
                proc,
                limit,
                spool_limit,
                time.monotonic() + timeout,
                lambda: False,
                _make_terminator(terminations),
            )
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        self.assertIsNotNone(streams, "capture unexpectedly timed out")
        self.assertEqual(terminations, [])
        return stdout_data, stderr_data, streams

    def test_captures_both_pipes(self):
        out = b"stdout-first\nstdout-last\n"
        err = b"stderr-first\nstderr-last\n"
        _, _, (stdout, stderr) = self._capture(out, err)

        self.assertEqual(stdout.text("utf-8"), out.decode())
        self.assertEqual(stderr.text("utf-8"), err.decode())
        self.assertFalse(stdout.truncated)
        self.assertFalse(stderr.truncated)
        self.assertIsNone(stdout.spool_path)
        self.assertIsNone(stderr.spool_path)

    def test_exact_limit_is_not_truncated(self):
        exact = b"A" * 64
        _, _, (stdout, stderr) = self._capture(exact, b"", limit=64)

        self.assertEqual(stdout.size, 64)
        self.assertFalse(stdout.truncated)
        self.assertEqual(stdout.text("utf-8"), exact.decode())
        self.assertNotIn("truncated", stdout.text("utf-8"))
        self.assertFalse(stderr.truncated)

    def test_one_byte_over_limit_is_truncated(self):
        over = b"A" * 65
        _, _, (stdout, _) = self._capture(over, b"", limit=64)

        self.assertEqual(stdout.size, 65)
        self.assertTrue(stdout.truncated)
        text = stdout.text("utf-8")
        self.assertIn("[stdout truncated: 65 bytes received, cap 64 bytes]", text)
        self.assertLessEqual(len(stdout.head) + len(stdout.tail), 64)

    def test_truncation_omits_long_utf8_single_line_on_both_pipes(self):
        data = ("首" + "界" * 32 + "尾").encode("utf-8")
        _, _, streams = self._capture(data, data, limit=32)

        for name, stream in zip(("stdout", "stderr"), streams):
            self.assertEqual(
                stream.text("utf-8"), f"[{name} truncated: {len(data)} bytes received, cap 32 bytes]"
            )

    def test_truncation_keeps_complete_lines_and_drops_cut_token(self):
        prefix = b"padding-line-before\n"
        # This synthetic token straddles the head boundary at limit // 2.
        token = b"SYNTHETIC_TOKEN_" + b"Q" * 60
        data = prefix + token + b"\n" + b"tail-" + b"z" * 200 + b"\r\nlast line"
        _, _, (stdout, _) = self._capture(data, b"", limit=100)

        text = stdout.text("utf-8")
        self.assertEqual(
            text, f"padding-line-before\n[stdout truncated: {len(data)} bytes received, cap 100 bytes]\nlast line"
        )

    def test_owner_only_spool_has_all_bytes_and_logs_path(self):
        # Custom child to avoid embedding tens of KB in argv.
        code = (
            "import os\n"
            "data = b'0123456789abcdef' * 3000\n"
            "view = memoryview(data)\n"
            "while view:\n"
            "    n = os.write(1, view)\n"
            "    view = view[n:]\n"
        )
        expected = b"0123456789abcdef" * 3000
        proc = _spawn(code)
        spool_path = None
        try:
            with self.assertLogs("cron.scheduler", level="INFO") as captured:
                streams = script_output.capture_script_output(
                    proc,
                    1000,
                    100000,
                    time.monotonic() + 15,
                    lambda: False,
                    _make_terminator([]),
                )
            self.assertIsNotNone(streams)
            stdout, _ = streams
            self.assertTrue(stdout.truncated)
            self.assertEqual(stdout.size, len(expected))

            messages = [line for line in captured.output if "saved locally to" in line]
            self.assertEqual(len(messages), 1, captured.output)
            spool_path = messages[0].split("saved locally to ", 1)[1].strip()
            self.assertTrue(os.path.isfile(spool_path))
            mode = stat.S_IMODE(os.stat(spool_path).st_mode)
            if os.name == "posix":
                self.assertEqual(mode & 0o077, 0, f"spool is not owner-only: {oct(mode)}")
            with open(spool_path, "rb") as handle:
                self.assertEqual(handle.read(), expected)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if spool_path and os.path.exists(spool_path):
                os.unlink(spool_path)
                os.rmdir(os.path.dirname(spool_path))

    def test_spool_quota_unlinks_incomplete_log(self):
        stream = script_output._Stream("stdout", limit=10, spool_limit=25)
        try:
            stream.feed(b"a" * 11)
            self.assertTrue(stream.truncated)
            path = stream.spool_path
            self.assertIsNotNone(path)
            self.assertTrue(os.path.isfile(path))

            stream.feed(b"b" * 30)
            self.assertEqual(stream.size, 41)
            self.assertIsNone(stream.spool_path)
            self.assertFalse(os.path.exists(path))
        finally:
            stream.discard_spool()

    def test_timeout_terminates_and_closes_pipes(self):
        proc = _spawn("import time\ntime.sleep(30)\n")
        calls = []
        started = time.monotonic()
        try:
            result = script_output.capture_script_output(
                proc,
                1024,
                0,
                time.monotonic() + 0.3,
                lambda: False,
                _make_terminator(calls),
            )
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        self.assertIsNone(result)
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(len(calls), 1)
        self.assertIsNotNone(proc.poll())
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.stderr.closed)

    def test_cancellation_terminates_and_closes_pipes(self):
        proc = _spawn("import time\ntime.sleep(30)\n")
        calls = []
        try:
            result = script_output.capture_script_output(
                proc,
                1024,
                0,
                time.monotonic() + 30,
                lambda: True,
                _make_terminator(calls),
            )
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        self.assertIsNone(result)
        self.assertEqual(len(calls), 1)
        self.assertIsNotNone(proc.poll())
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.stderr.closed)

    def test_mixed_line_endings_and_malformed_utf8_under_cap(self):
        data = b"alpha\r\nbeta\rgamma\n\xff\xfeomega\n"
        _, _, (stdout, _) = self._capture(data, b"", limit=1024)

        self.assertFalse(stdout.truncated)
        expected = "alpha\nbeta\ngamma\n\ufffd\ufffdomega\n"
        self.assertEqual(stdout.text("utf-8"), expected)
