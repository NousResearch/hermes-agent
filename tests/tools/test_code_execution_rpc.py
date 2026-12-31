"""Sandbox RPC authorization: drive the real generated ``hermes_tools._call()``
against the UDS server loop and the remote file-RPC poller, and check that only
the authenticated grant intersection is ever dispatched (#84271)."""

import fnmatch
import json
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from typing import Any, Callable, cast
from unittest.mock import MagicMock, patch

import pytest

from tools.code_execution_tool import _sandbox_tools_for, generate_hermes_tools_module


@pytest.mark.parametrize("first", ["tools.code_execution_rpc", "tools.code_kernel", "tools.code_kernel_remote"])
def test_execute_code_registered_after_sandbox_import(first):
    # Discovery runs once per interpreter, so each import order needs a fresh process.
    probe = """
import importlib, sys
importlib.import_module(sys.argv[1])
import tools.schemas
from tools.registry import registry
assert 'execute_code' in registry.get_all_tool_names(), 'execute_code not registered'
"""
    subprocess.run([sys.executable, "-c", probe, first], check=True, timeout=30)


def _mock_handle_function_call(function_name, function_args, task_id=None, user_task=None):
    if function_name == "terminal":
        cmd = function_args.get("command", "")
        return json.dumps({"output": f"mock output for: {cmd}", "exit_code": 0})
    return json.dumps({"error": f"Unknown tool in mock: {function_name}"})


class _FakeFileRpcEnvironment:
    """Map the remote poller's shell operations onto a local temp directory."""

    def __init__(self, rpc_dir):
        self.rpc_dir = rpc_dir

    def execute(self, command, cwd=None, timeout=None, *, stdin_data=None):
        if stdin_data is not None:
            result = subprocess.run(
                ["bash", "-c", command],
                input=stdin_data,
                text=True,
                capture_output=True,
                cwd=cwd,
                timeout=timeout,
                check=False,
            )
            return {"output": result.stdout, "returncode": result.returncode}

        parts = shlex.split(command)
        if parts[:2] == ["ls", "-1"]:
            pattern = os.path.normpath(parts[2])
            directory, filename = os.path.split(pattern)
            paths = sorted(
                os.path.join(directory, name)
                for name in os.listdir(directory)
                if fnmatch.fnmatch(name, filename)
            )
            return {"output": "\n".join(paths)}

        if parts[0] == "cat":
            with open(parts[1], encoding="utf-8") as request_file:
                return {"output": request_file.read()}

        if parts[:2] == ["rm", "-f"]:
            try:
                os.unlink(parts[2])
            except FileNotFoundError:
                pass
            return {"output": ""}

        raise AssertionError(f"Unexpected fake remote command: {command}")


class TestSandboxRpcAuthorization(unittest.TestCase):
    """Exercise the real generated _call() authorization boundaries."""

    _RPC_TOKEN = "test-rpc-token"
    _REQUESTS = (
        ("terminal", {"command": "echo denied"}),
        ("write_file", {"path": "blocked.txt", "content": "blocked"}),
    )

    @staticmethod
    def _dispatch_recorder(dispatched):
        def dispatch(function_name, function_args, task_id=None, user_task=None, **_identity):
            dispatched.append((function_name, function_args))
            return _mock_handle_function_call(
                function_name,
                function_args,
                task_id=task_id,
                user_task=user_task,
            )

        return dispatch

    def _run_uds_calls(self, enabled_tools, requests):
        from tools.code_execution_rpc import _rpc_server_loop

        allowed_tools = _sandbox_tools_for(enabled_tools)
        dispatched = []
        tool_call_log = []
        tool_call_counter = [0]
        stop_event = threading.Event()

        # A real Unix socket pair avoids sockaddr_un path limits in deeply
        # nested CI/base checkouts while preserving the RPC authorization loop.
        server_connection, client_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        with server_connection, client_socket:
            server_sock = MagicMock(spec=socket.socket)
            server_sock.accept.return_value = (server_connection, ("peer", 0))

            def run_server():
                with patch(
                    "tools.calls.handle_function_call",
                    side_effect=self._dispatch_recorder(dispatched),
                ):
                    _rpc_server_loop(
                        server_sock,
                        "test-task",
                        tool_call_log,
                        tool_call_counter,
                        max_tool_calls=10,
                        allowed_tools=allowed_tools,
                        stop_event=stop_event,
                        rpc_token=self._RPC_TOKEN,
                    )

            server_thread = threading.Thread(target=run_server, daemon=True)
            server_thread.start()
            namespace: dict[str, object] = {"__name__": "hermes_tools"}
            try:
                with patch.dict(
                    os.environ,
                    {
                        "HERMES_RPC_TOKEN": self._RPC_TOKEN,
                    },
                ):
                    exec(
                        generate_hermes_tools_module(
                            list(allowed_tools),
                            transport="uds",
                        ),
                        namespace,
                    )
                    namespace["_sock"] = client_socket
                    call = cast(
                        Callable[[str, dict[str, str]], dict[str, Any]],
                        namespace["_call"],
                    )
                    responses = [
                        call(tool_name, args)
                        for tool_name, args in requests
                    ]
            finally:
                client_sock = cast(Any, namespace.get("_sock"))
                if client_sock is not None:
                    client_sock.close()
                stop_event.set()
                server_sock.close()
                server_thread.join(timeout=5)

        self.assertFalse(server_thread.is_alive())
        return responses, dispatched

    def _run_file_calls(self, enabled_tools, requests):
        from tools.code_execution_tool import _rpc_poll_loop

        allowed_tools = _sandbox_tools_for(enabled_tools)
        dispatched = []
        tool_call_log = []
        tool_call_counter = [0]
        stop_event = threading.Event()

        with tempfile.TemporaryDirectory(prefix="hermes-rpc-") as temp_dir:
            rpc_dir = os.path.join(temp_dir, "rpc")
            os.mkdir(rpc_dir)
            env = _FakeFileRpcEnvironment(rpc_dir)

            def run_poller():
                with patch(
                    "tools.calls.handle_function_call",
                    side_effect=self._dispatch_recorder(dispatched),
                ):
                    _rpc_poll_loop(
                        env,
                        rpc_dir,
                        "test-task",
                        tool_call_log,
                        tool_call_counter,
                        max_tool_calls=10,
                        allowed_tools=allowed_tools,
                        stop_event=stop_event,
                        rpc_token=self._RPC_TOKEN,
                    )

            poller_thread = threading.Thread(target=run_poller, daemon=True)
            poller_thread.start()
            namespace = {"__name__": "hermes_tools"}
            try:
                with patch.dict(
                    os.environ,
                    {
                        "HERMES_RPC_DIR": rpc_dir,
                        "HERMES_RPC_TOKEN": self._RPC_TOKEN,
                    },
                ):
                    exec(
                        generate_hermes_tools_module(
                            list(allowed_tools),
                            transport="file",
                        ),
                        namespace,
                    )
                    call = cast(
                        Callable[[str, dict[str, str]], dict[str, Any]],
                        namespace["_call"],
                    )
                    responses = [
                        call(tool_name, args)
                        for tool_name, args in requests
                    ]
            finally:
                stop_event.set()
                poller_thread.join(timeout=5)

        self.assertFalse(poller_thread.is_alive())
        return responses, dispatched

    @unittest.skipIf(sys.platform == "win32", "UDS not available on Windows")
    def test_uds_empty_and_nonoverlapping_grants_reject_both_tools(self):
        for enabled_tools in ([], ["vision_analyze"]):
            with self.subTest(enabled_tools=enabled_tools):
                responses, dispatched = self._run_uds_calls(
                    enabled_tools,
                    self._REQUESTS,
                )

                for response, (tool_name, _) in zip(responses, self._REQUESTS):
                    self.assertIn(
                        f"Tool '{tool_name}' is not available",
                        response.get("error", ""),
                    )
                self.assertEqual(dispatched, [])

    @unittest.skipIf(sys.platform == "win32", "UDS not available on Windows")
    def test_uds_partial_grant_dispatches_only_the_intersection(self):
        responses, dispatched = self._run_uds_calls(
            ["terminal", "vision_analyze"],
            (
                ("terminal", {"command": "echo allowed"}),
                ("write_file", {"path": "blocked.txt", "content": "blocked"}),
            ),
        )

        self.assertIn("mock output for: echo allowed", responses[0].get("output", ""))
        self.assertIn("Available: terminal", responses[1].get("error", ""))
        self.assertEqual([name for name, _ in dispatched], ["terminal"])

    @pytest.mark.platforms("posix")  # AF_UNIX socket pair
    def test_uds_surrogate_tool_result_keeps_persistent_rpc_connection_alive(self):
        from tools.code_execution_rpc import _rpc_server_loop

        server_connection, client_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        client_socket.settimeout(10)  # a server that stopped answering fails the read instead of hanging it
        server_sock = MagicMock(spec=socket.socket)
        server_sock.accept.return_value = (server_connection, ("peer", 0))
        stop_event = threading.Event()
        tool_call_counter = [0]
        responses = iter((
            json.dumps({"output": "\udcff"}, ensure_ascii=False),
            json.dumps({"output": "still alive"}),
        ))

        def dispatch(_tool_name, _tool_args):
            return next(responses)

        server_thread = threading.Thread(
            target=_rpc_server_loop,
            args=(server_sock, "test-task", [], tool_call_counter, 10,
                  frozenset({"terminal"}), stop_event, self._RPC_TOKEN),
            kwargs={"dispatch": dispatch},
            daemon=True,
        )

        with server_connection, client_socket:
            server_thread.start()
            client = client_socket.makefile("rwb")
            try:
                for expected in ("\udcff", "still alive"):
                    client.write((json.dumps({
                        "token": self._RPC_TOKEN,
                        "tool": "terminal",
                        "args": {},
                    }) + "\n").encode("utf-8"))
                    client.flush()
                    self.assertEqual(json.loads(client.readline())["output"], expected)
            finally:
                try:
                    client_socket.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                client.close()
                stop_event.set()
                server_sock.close()
                server_thread.join(timeout=5)

        self.assertFalse(server_thread.is_alive())

    def _serve_raw_lines(self, dispatched):
        """``(client file, close)`` on the production server loop, for raw request lines."""
        from tools.code_execution_rpc import _rpc_server_loop

        server_connection, client_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        client_socket.settimeout(10)
        server_sock = MagicMock(spec=socket.socket)
        server_sock.accept.return_value = (server_connection, ("peer", 0))
        stop_event = threading.Event()

        def dispatch(tool_name, tool_args):
            dispatched.append((tool_name, tool_args))
            return json.dumps({"output": "served"})

        server_thread = threading.Thread(
            target=_rpc_server_loop,
            args=(server_sock, "test-task", [], [0], 10, frozenset({"terminal"}), stop_event, self._RPC_TOKEN),
            kwargs={"dispatch": dispatch}, daemon=True,
        )
        server_thread.start()
        client = client_socket.makefile("rwb")

        def close():
            stop_event.set()
            for end in (client_socket, server_connection):
                try:
                    end.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            client.close()
            client_socket.close()
            server_thread.join(timeout=5)
            server_connection.close()
            self.assertFalse(server_thread.is_alive())

        return client, close

    @pytest.mark.platforms("posix")  # AF_UNIX socket pair
    def test_uds_request_that_cannot_carry_the_token_is_refused_and_the_connection_keeps_serving(self):
        dispatched = []
        client, close = self._serve_raw_lines(dispatched)
        try:
            # None of these can match the token: not an object, a token no UTF-8 text encodes, a non-text token,
            # and JSON the parser itself gives up on (a number too long to convert, nesting too deep to
            # parse or to print). Each is answered as an error, whichever step turned it down.
            for line in (b"[1]", b"5", b"null", b'"terminal"', b'{"token": "\\ud800", "tool": "terminal", "args": {}}',
                         b'{"token": ["test-rpc-token"], "tool": "terminal", "args": {}}',
                         b"1" * 5000, b'{"token": ' + b"1" * 5000 + b"}",
                         b"[" * 200_000 + b"]" * 200_000,
                         b'{"token": ' + b"[" * 60_000 + b"]" * 60_000 + b"}"):
                client.write(line + b"\n")
                client.flush()
                self.assertRegex(json.loads(client.readline()).get("error", ""), "Unauthorized|Invalid RPC request",
                                 line[:60])
            client.write((json.dumps({"token": self._RPC_TOKEN, "tool": "terminal", "args": {}}) + "\n").encode())
            client.flush()
            self.assertEqual(json.loads(client.readline()), {"output": "served"})
        finally:
            close()
        self.assertEqual(dispatched, [("terminal", {})])

    @pytest.mark.platforms("posix")  # AF_UNIX socket pair
    def test_uds_unterminated_request_past_the_size_limit_is_answered_and_dropped(self):
        dispatched = []
        with patch("tools.code_execution_rpc.MAX_RPC_REQUEST_BYTES", 4096):
            client, close = self._serve_raw_lines(dispatched)
            try:
                # A terminated request at the limit is served.
                padded = json.dumps({"token": self._RPC_TOKEN, "tool": "terminal", "args": {}}).encode().ljust(4096)
                client.write(padded + b"\n")
                client.flush()
                self.assertEqual(json.loads(client.readline()), {"output": "served"})
                # One that keeps growing without ending is refused before anything is parsed.
                client.write(b"x" * 8192)
                client.flush()
                self.assertIn("too large", json.loads(client.readline()).get("error", ""))
                self.assertEqual(client.readline(), b"")  # the server hung up
            finally:
                close()
        self.assertEqual(dispatched, [("terminal", {})])

    def test_file_empty_and_nonoverlapping_grants_reject_both_tools(self):
        for enabled_tools in ([], ["vision_analyze"]):
            with self.subTest(enabled_tools=enabled_tools):
                responses, dispatched = self._run_file_calls(
                    enabled_tools,
                    self._REQUESTS,
                )

                for response, (tool_name, _) in zip(responses, self._REQUESTS):
                    self.assertIn(
                        f"Tool '{tool_name}' is not available",
                        response.get("error", ""),
                    )
                self.assertEqual(dispatched, [])

    def test_file_partial_grant_dispatches_only_the_intersection(self):
        responses, dispatched = self._run_file_calls(
            ["terminal", "vision_analyze"],
            (
                ("terminal", {"command": "echo allowed"}),
                ("write_file", {"path": "blocked.txt", "content": "blocked"}),
            ),
        )

        self.assertIn("mock output for: echo allowed", responses[0].get("output", ""))
        self.assertIn("Available: terminal", responses[1].get("error", ""))
        self.assertEqual([name for name, _ in dispatched], ["terminal"])



class TestRpcServerConnectionBounds(unittest.TestCase):
    """The RPC loop bounds request lines, honors the idle contract, and stops promptly."""

    _TOKEN = "secret-token"

    @staticmethod
    def _read_line(sock):
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                raise AssertionError("connection closed without a response")
            buf += chunk
        return json.loads(buf.split(b"\n", 1)[0].decode())

    def _start_raw_server(self, rpc_token=None):
        from tools.code_execution_rpc import _rpc_server_loop

        server_connection, client_socket = socket.socketpair()
        client_socket.settimeout(15)
        server_sock = MagicMock(spec=socket.socket)
        server_sock.accept.return_value = (server_connection, ("peer", 0))
        stop_event = threading.Event()
        dispatched = []

        def dispatch(tool_name, tool_args):
            dispatched.append(tool_name)
            return json.dumps({"output": "served"})

        thread = threading.Thread(
            target=_rpc_server_loop,
            args=(server_sock, "test-task", [], [0], 10, frozenset({"terminal"}), stop_event,
                  rpc_token or self._TOKEN),
            kwargs={"dispatch": dispatch}, daemon=True,
        )
        thread.start()

        def close():
            stop_event.set()
            for end in (client_socket, server_connection):
                try:
                    end.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            client_socket.close()
            thread.join(timeout=5)
            server_connection.close()
            self.assertFalse(thread.is_alive())

        return client_socket, stop_event, thread, dispatched, close

    def _valid_request(self):
        return (json.dumps({"tool": "terminal", "args": {"command": "echo hi"},
                             "token": self._TOKEN}) + "\n").encode()

    def test_terminated_oversized_line_resyncs_and_connection_survives(self):
        with patch("tools.code_execution_rpc.MAX_RPC_REQUEST_BYTES", 256):
            cli, stop_event, thread, dispatched, close = self._start_raw_server()
            try:
                cli.sendall(b"x" * 257 + b"\n")
                resp = self._read_line(cli)
                self.assertIn("too large", resp.get("error", ""))
                self.assertIn("size limit", resp.get("error", ""))
                self.assertEqual(dispatched, [])
                cli.sendall(self._valid_request())
                self._read_line(cli)
                self.assertEqual(dispatched, ["terminal"])
            finally:
                close()
            self.assertFalse(thread.is_alive())

    def test_request_at_exact_cap_boundary(self):
        """A line of exactly the cap is processed; one byte over gets the size error."""
        with patch("tools.code_execution_rpc.MAX_RPC_REQUEST_BYTES", 128):
            cli, stop_event, thread, dispatched, close = self._start_raw_server()
            try:
                cli.sendall(b"x" * 128 + b"\n")
                resp = self._read_line(cli)
                self.assertIn("Invalid RPC request", resp.get("error", ""))
                cli.sendall(b"x" * 129 + b"\n")
                resp = self._read_line(cli)
                self.assertIn("size limit", resp.get("error", ""))
                self.assertEqual(dispatched, [])
            finally:
                close()
            self.assertFalse(thread.is_alive())

    def test_unterminated_oversized_request_is_answered_and_dropped(self):
        with patch("tools.code_execution_rpc.MAX_RPC_REQUEST_BYTES", 4096), \
             patch("tools.code_execution_rpc._RPC_DRAIN_S", 0.2):
            cli, stop_event, thread, dispatched, close = self._start_raw_server()
            try:
                cli.sendall(b"x" * 8192)
                resp = self._read_line(cli)
                self.assertIn("too large", resp.get("error", ""))
                thread.join(timeout=10)
                self.assertFalse(thread.is_alive())
                self.assertEqual(cli.recv(65536), b"")
                self.assertEqual(dispatched, [])
            finally:
                close()

    def test_non_dict_request_rejected_and_connection_survives(self):
        cli, stop_event, thread, dispatched, close = self._start_raw_server()
        try:
            cli.sendall(b"[1]\n")
            resp = self._read_line(cli)
            self.assertIn("Invalid RPC request", resp.get("error", ""))
            cli.sendall(self._valid_request())
            self._read_line(cli)
            self.assertEqual(dispatched, ["terminal"])
        finally:
            close()
        self.assertFalse(thread.is_alive())

    def test_stop_event_releases_held_connection(self):
        """A connected peer that stops sending must not pin the server past teardown."""
        cli, stop_event, thread, dispatched, close = self._start_raw_server()
        try:
            cli.sendall(self._valid_request())
            self._read_line(cli)
            stop_event.set()
            thread.join(timeout=10)
            # Assert before cleanup: closing the client would unblock recv and mask a thread
            # that ignored stop_event.
            self.assertFalse(thread.is_alive())
        finally:
            close()

    def test_silent_connection_reaped_at_idle_timeout(self):
        """The idle deadline is armed once and only resets on received bytes: a silent peer is
        reaped at the deadline, with no help from stop_event."""
        with patch("tools.code_execution_rpc._RPC_IDLE_S", 3.0), \
             patch("tools.code_execution_rpc._RPC_RECV_POLL_S", 0.1):
            cli, stop_event, thread, dispatched, close = self._start_raw_server()
            try:
                thread.join(timeout=15)
                self.assertFalse(thread.is_alive())
                self.assertEqual(cli.recv(65536), b"")
            finally:
                close()

    def test_idle_deadline_resets_on_received_bytes(self):
        """Activity keeps the connection alive past the idle window."""
        with patch("tools.code_execution_rpc._RPC_IDLE_S", 3.0), \
             patch("tools.code_execution_rpc._RPC_RECV_POLL_S", 0.1):
            cli, stop_event, thread, dispatched, close = self._start_raw_server()
            try:
                for _ in range(6):
                    cli.sendall(self._valid_request())
                    self._read_line(cli)
                    time.sleep(0.8)  # health: allow HX013 -- pacing requests inside the idle window is the behaviour under test
                self.assertTrue(thread.is_alive())
                self.assertEqual(dispatched, ["terminal"] * 6)
            finally:
                close()


class TestScriptCallLogHidesSecrets(unittest.TestCase):
    """The call log and ``tool_errors`` follow the rule of the script output they stand beside (#168092)."""

    _TOKEN = "ghp_" + "Qz7" * 12

    def _errors(self, error, enabled=True, command="ls"):
        from tools.code_execution_rpc import _handle_rpc_request, tool_errors_since

        log = []
        with patch("agent.redact._REDACT_ENABLED", enabled):
            _handle_rpc_request(
                {"tool": "terminal", "args": {"command": command}}, allowed_tools=frozenset({"terminal"}),
                tool_call_counter=[0], max_tool_calls=5, dispatch=lambda _name, _args: json.dumps({"error": error}),
                tool_call_log=log, call_start=0.0, where="test")
            self.assertNotIn(command, str(log))  # the arguments are not kept
            return "".join(e["error"] for e in tool_errors_since(log))

    def test_a_secret_is_hidden_wherever_the_length_limit_falls(self):
        for pad in (0, *range(255, 300, 3)):
            error = self._errors("y" * pad + " " + self._TOKEN)
            self.assertNotIn(self._TOKEN[:9], error, pad)
            self.assertTrue(error.startswith("y" * min(pad, 200)))

    def test_a_secret_in_a_structured_error_is_hidden(self):
        for before in ("\n", "\t", "\x1b[32m"):
            for error in ({"message": f"denied {before}{self._TOKEN}"}, [{"detail": [f"denied {before}{self._TOKEN}"]}]):
                shown = self._errors(error)
                self.assertIn("denied", shown)
                self.assertNotIn(self._TOKEN[:9], shown)

    def test_a_failed_call_is_listed_when_its_whole_error_is_a_secret(self):
        key = "-----BEGIN PRIVATE KEY-----\n" + "MIIEvQIBADANBgkq" * 40 + "\n-----END PRIVATE KEY-----"
        error = self._errors(key)
        self.assertTrue(error)
        self.assertNotIn("MIIEvQIBADANBgkq", error)

    def test_text_without_a_secret_and_an_opted_out_user_see_what_they_saw(self):
        self.assertEqual(self._errors("e" * 20_000), "e" * 300)
        self.assertEqual(self._errors({"code": 7, "why": "a\nb"}), str({"code": 7, "why": "a\nb"}))
        self.assertEqual(self._errors(self._TOKEN, enabled=False), self._TOKEN)
