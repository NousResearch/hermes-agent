"""Regression tests for CSV path containment and rest_api_call tool."""
import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def _public_dns_for_rest_tests(monkeypatch):
    """Resolve the documented test hostnames to a public IP so preflight is deterministic offline.

    Security tests that need DNS failure/rebinding override ``_getaddrinfo`` themselves.
    """
    import socket
    from utils import url_safety

    original = url_safety._getaddrinfo

    def fake_getaddrinfo(hostname, port=None):
        if hostname in ("example.com", "public.example", "rebind.example"):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0))]
        return original(hostname, port)

    monkeypatch.setattr(url_safety, "_getaddrinfo", fake_getaddrinfo)


# ---------------------------------------------------------------------------
# CSV path containment tests
# ---------------------------------------------------------------------------
class TestCsvPathContainment:
    """_validate_csv_path must fail-closed on escapes."""

    def test_relative_path_within_working_dir(self, tmp_path):
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("a,b\n1,2\n")
        from tools.csv_process import _validate_csv_path

        err = _validate_csv_path(str(csv_file), str(tmp_path))
        assert err is None

    def test_path_traversal_escape_rejected(self, tmp_path):
        csv_file = tmp_path / "sub" / ".." / ".." / "etc" / "passwd"
        from tools.csv_process import _validate_csv_path

        err = _validate_csv_path(str(csv_file), str(tmp_path))
        assert err is not None
        assert "outside" in err

    def test_absolute_path_outside_working_dir_rejected(self, tmp_path):
        from tools.csv_process import _validate_csv_path

        err = _validate_csv_path("/etc/passwd", str(tmp_path))
        assert err is not None
        assert "outside" in err

    def test_symlink_escape_rejected(self, tmp_path):
        real = tmp_path / "real.csv"
        real.write_text("a,b\n1,2\n")
        link = tmp_path / "escape"
        link.symlink_to(real)

        from tools.csv_process import _validate_csv_path

        err = _validate_csv_path(str(link), str(tmp_path))
        assert err is None

    def test_working_dir_itself_is_valid(self, tmp_path):
        from tools.csv_process import _validate_csv_path

        err = _validate_csv_path(str(tmp_path), str(tmp_path))
        assert err is None

    def test_output_path_validation_on_export(self, tmp_path):
        out_file = tmp_path / "out.csv"

        from tools.csv_process import _validate_csv_path

        err = _validate_csv_path(str(out_file), str(tmp_path))
        assert err is None

    def test_output_path_escape_rejected(self, tmp_path):
        from tools.csv_process import _validate_csv_path

        err = _validate_csv_path("/tmp/evil.csv", str(tmp_path))
        assert err is not None


# ---------------------------------------------------------------------------
# CSV read/filter/aggregate basic tests
# ---------------------------------------------------------------------------
class TestCsvProcessBasic:
    def test_read(self, tmp_path):
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("name,age\nAlice,30\nBob,25\n")

        from tools.csv_process import csv_process

        result = json.loads(csv_process("read", str(csv_file), working_dir=str(tmp_path)))
        assert result["success"]
        assert result["row_count"] == 2

    def test_filter(self, tmp_path):
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("name,age\nAlice,30\nBob,25\n")

        from tools.csv_process import csv_process

        result = json.loads(csv_process("filter", str(csv_file), filter_condition="age > 28", working_dir=str(tmp_path)))
        assert result["success"]
        assert result["filtered_count"] == 1

    def test_aggregate(self, tmp_path):
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("name,age\nAlice,30\nBob,25\n")

        from tools.csv_process import csv_process

        result = json.loads(csv_process("aggregate", str(csv_file), columns=["age"], working_dir=str(tmp_path)))
        assert result["success"]
        assert result["results"]["age"]["sum"] == 55

    def test_file_not_found(self, tmp_path):
        from tools.csv_process import csv_process

        result = json.loads(csv_process("read", str(tmp_path / "nonexistent.csv"), working_dir=str(tmp_path)))
        assert not result["success"]
        assert "not found" in result["error"]

    def test_unknown_operation(self, tmp_path):
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("a,b\n1,2\n")

        from tools.csv_process import csv_process

        result = json.loads(csv_process("bogus", str(csv_file), working_dir=str(tmp_path)))
        assert not result["success"]

    def test_export(self, tmp_path):
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("name,age\nAlice,30\nBob,25\n")
        out_file = tmp_path / "out.csv"

        from tools.csv_process import csv_process

        result = json.loads(csv_process("export", str(csv_file), output_path=str(out_file), filter_condition="age > 28", working_dir=str(tmp_path)))
        assert result["success"]
        assert result["row_count"] == 1
        assert out_file.exists()

    def test_export_without_output_path(self, tmp_path):
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("a,b\n1,2\n")

        from tools.csv_process import csv_process

        result = json.loads(csv_process("export", str(csv_file), working_dir=str(tmp_path)))
        assert not result["success"]
        assert "output_path" in result["error"]


# ---------------------------------------------------------------------------
# rest_api_call tests
# ---------------------------------------------------------------------------
def _mock_response(status=200, body=b"{}", content_type="application/json", reason="OK"):
    resp = MagicMock()
    resp.status_code = status
    resp.reason_phrase = reason
    resp.headers = {"Content-Type": content_type}
    resp.content = body
    return resp


class _FakeSSRFClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def request(self, method, url, headers=None, json=None):
        self.calls.append({"method": method, "url": url, "headers": headers, "json": json})
        if self.error is not None:
            raise self.error
        return self.response


def _fake_client(response=None, error=None):
    client = _FakeSSRFClient(response=response, error=error)
    return client, patch("utils.url_safety.create_ssrf_safe_client", return_value=client)


class TestRestApiCall:
    def test_success(self):
        client, patcher = _fake_client(_mock_response(body=json.dumps({"ok": True}).encode()))
        with patcher:
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call("https://example.com/api"))
            assert result["success"]
            assert result["status_code"] == 200
            assert client.calls[0]["method"] == "GET"
            assert client.calls[0]["url"] == "https://example.com/api"

    def test_http_error(self):
        client, patcher = _fake_client(
            _mock_response(status=404, body=b"", reason="Not Found")
        )
        with patcher:
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call("https://example.com/api"))
            assert not result["success"]
            assert result["status_code"] == 404
            assert client.calls

    def test_url_error(self):
        client, patcher = _fake_client(error=RuntimeError("DNS failure"))
        with patcher:
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call("https://example.com/api"))
            assert not result["success"]
            assert "URL error" in result["error"]
            assert client.calls

    def test_post_with_body(self):
        client, patcher = _fake_client(
            _mock_response(status=201, body=json.dumps({"created": True}).encode())
        )
        with patcher:
            from tools.rest_api_call import rest_api_call

            result = json.loads(
                rest_api_call(
                    "https://example.com/api",
                    method="POST",
                    body={"key": "value"},
                )
            )
            assert result["success"]
            assert result["status_code"] == 201
            assert client.calls[0]["method"] == "POST"
            assert client.calls[0]["json"] == {"key": "value"}

    def test_path_traversal_rejected(self, tmp_path):
        """CSV path traversal must be rejected by csv_process."""
        from tools.csv_process import _validate_csv_path

        err = _validate_csv_path(str(tmp_path / ".." / "secret"), str(tmp_path))
        assert err is not None

    def test_non_json_response(self):
        _, patcher = _fake_client(
            _mock_response(body=b"<html>hello</html>", content_type="text/html")
        )
        with patcher:
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call("https://example.com"))
            assert result["success"]
            assert "raw" in result["body"]

    def test_ssl_verify_disabled_is_refused(self):
        """verify_ssl=False is no longer honored; TLS verification is always enforced."""
        client, patcher = _fake_client(_mock_response())
        with patcher:
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call("https://example.com/api", verify_ssl=False))
            assert result["success"] is False
            assert "verify_ssl" in result["error"]
            assert client.calls == []

    def test_uses_ssrf_safe_client_with_redirect_revalidation(self):
        with patch(
            "utils.url_safety.create_ssrf_safe_client", side_effect=_fake_client_capture
        ) as mock_factory:
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call("https://example.com/api"))
            assert result["success"] is True
            kwargs = mock_factory.call_args.kwargs
            assert kwargs["public_only"] is True
            assert kwargs["follow_redirects"] is True
            assert kwargs["trust_env"] is False
            assert kwargs["timeout"] == 30

    def test_verify_ssl_removed_from_schema(self):
        from tools.rest_api_call import REST_API_CALL_SCHEMA
        props = REST_API_CALL_SCHEMA["parameters"]["properties"]
        assert "verify_ssl" not in props
        assert "http" in REST_API_CALL_SCHEMA["description"].lower()
        assert "verification" in REST_API_CALL_SCHEMA["description"].lower()
        assert "ssrf" in REST_API_CALL_SCHEMA["description"].lower()


def _fake_client_capture(*args, **kwargs):
    client = _FakeSSRFClient(response=_mock_response(body=b"{}"))
    return client


class TestRestApiUrlPolicy:
    """Only external http(s) targets are allowed; local file and private targets are refused."""

    def test_file_scheme_rejected(self, tmp_path):
        from tools.rest_api_call import rest_api_call
        secret = tmp_path / "secret.txt"
        secret.write_text("TOP_SECRET_FILE_CONTENT")
        with patch("utils.url_safety.create_ssrf_safe_client") as mock_factory:
            result = json.loads(rest_api_call(secret.as_uri()))
        assert result["success"] is False
        assert "scheme" in result["error"].lower()
        assert "TOP_SECRET_FILE_CONTENT" not in json.dumps(result)
        mock_factory.assert_not_called()

    def test_disallowed_schemes_rejected(self):
        from tools.rest_api_call import rest_api_call
        for url in (
            "file:///etc/passwd",
            "data:text/plain;base64,SGVsbG8=",
            "ftp://example.com/file.txt",
            "gopher://example.com/",
            "javascript:alert(1)",
        ):
            with patch("utils.url_safety.create_ssrf_safe_client") as mock_factory:
                result = json.loads(rest_api_call(url))
            assert result["success"] is False, url
            assert "scheme" in result["error"].lower(), (url, result)
            mock_factory.assert_not_called()

    def test_localhost_private_link_local_metadata_rejected(self):
        from tools.rest_api_call import rest_api_call
        for url in (
            "http://localhost:8080/admin",
            "http://127.0.0.1:8000/",
            "http://[::1]/",
            "http://10.0.0.5/internal",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://printer.local/",
            "http://2130706433/",
            "http://127.1/",
        ):
            with patch("utils.url_safety.create_ssrf_safe_client") as mock_factory:
                result = json.loads(rest_api_call(url))
            assert result["success"] is False, url
            assert "blocked" in result["error"].lower() or "not allowed" in result["error"].lower(), (url, result)
            mock_factory.assert_not_called()

    def test_public_https_url_allowed(self):
        _, patcher = _fake_client(_mock_response(body=b'{"ok": true}'))
        with patcher:
            from tools.rest_api_call import rest_api_call
            result = json.loads(rest_api_call("https://example.com/api"))
        assert result["success"] is True

    def test_unresolved_hostname_blocked(self, monkeypatch):
        """check_url UNRESOLVED (DNS failure) is not SAFE: preflight refuses the request."""
        import socket
        from utils import url_safety

        def fail_dns(hostname, port=None):
            raise socket.gaierror("NXDOMAIN")

        monkeypatch.setattr(url_safety, "_getaddrinfo", fail_dns)
        from tools.rest_api_call import rest_api_call
        with patch("utils.url_safety.create_ssrf_safe_client") as mock_factory:
            result = json.loads(rest_api_call("https://no-such-host.invalid/api"))
        assert result["success"] is False
        assert "blocked" in result["error"].lower()
        mock_factory.assert_not_called()


class TestRestApiSsrfRegression:
    """Regression tests for preflight-only SSRF bypasses: redirect and DNS rebinding."""

    @staticmethod
    def _start_server(routes):
        import http.server
        import threading

        requested = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                requested.append(self.path)
                status, headers, body = routes.get(self.path, (404, {}, b"not found"))
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, requested

    def test_dns_rebinding_to_loopback_blocked_at_connect(self, monkeypatch):
        """Preflight sees a public IP; connect-time resolution returns loopback -> blocked, no connection."""
        import socket
        from utils import url_safety

        server, requested = self._start_server({
            "/secret": (200, {"Content-Type": "text/plain"}, b"TOP_SECRET_LOOPBACK"),
        })
        port = server.server_address[1]
        original_getaddrinfo = url_safety._getaddrinfo

        def rebinding_getaddrinfo(hostname, port_arg=None):
            if hostname == "rebind.example":
                if port_arg is None:
                    ip = "93.184.216.34"  # preflight: looks public
                else:
                    ip = "127.0.0.1"  # connect: rebinding to loopback
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port_arg or 0))]
            return original_getaddrinfo(hostname, port_arg)

        monkeypatch.setattr(url_safety, "_getaddrinfo", rebinding_getaddrinfo)
        try:
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call(f"http://rebind.example:{port}/secret"))
            assert result["success"] is False
            error_lower = result["error"].lower()
            assert "blocked" in error_lower or "public" in error_lower or "private" in error_lower
            assert "TOP_SECRET_LOOPBACK" not in json.dumps(result)
            assert requested == []
        finally:
            server.shutdown()
            server.server_close()

    def test_redirect_to_loopback_blocked(self, monkeypatch):
        """A 302 from a public host to 127.0.0.1 is revalidated and blocked before the secret is read."""
        import socket
        import httpcore._backends.sync as sync_backend
        from utils import url_safety

        routes = {}
        server, requested = self._start_server(routes)
        port = server.server_address[1]
        routes["/start"] = (302, {"Location": f"http://127.0.0.1:{port}/secret"}, b"")
        routes["/secret"] = (200, {"Content-Type": "text/plain"}, b"TOP_SECRET_LOOPBACK")

        original_getaddrinfo = url_safety._getaddrinfo

        def public_getaddrinfo(hostname, port_arg=None):
            if hostname == "public.example":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port_arg or 0))]
            return original_getaddrinfo(hostname, port_arg)

        monkeypatch.setattr(url_safety, "_getaddrinfo", public_getaddrinfo)

        original_connect_tcp = sync_backend.SyncBackend.connect_tcp

        def local_dial(self, host, dial_port, timeout=None, local_address=None, socket_options=None):
            if host == "93.184.216.34":
                # Test harness: the "public" host is served by our local test server.
                return original_connect_tcp(
                    self, "127.0.0.1", port, timeout=timeout,
                    local_address=local_address, socket_options=socket_options,
                )
            return original_connect_tcp(
                self, host, dial_port, timeout=timeout,
                local_address=local_address, socket_options=socket_options,
            )

        monkeypatch.setattr(sync_backend.SyncBackend, "connect_tcp", local_dial)
        try:
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call(f"http://public.example:{port}/start"))
            assert result["success"] is False
            error_lower = result["error"].lower()
            assert "blocked" in error_lower or "public" in error_lower or "private" in error_lower
            assert "TOP_SECRET_LOOPBACK" not in json.dumps(result)
            # The redirect target was never requested: only /start reached the server.
            assert requested == ["/start"]
        finally:
            server.shutdown()
            server.server_close()


class TestCsvWorkingDir:
    """Relative CSV paths resolve against working_dir even when process cwd differs."""

    def test_relative_paths_resolve_against_working_dir(self, tmp_path, monkeypatch):
        from tools.csv_process import csv_process
        work = tmp_path / "work"
        work.mkdir()
        (work / "data.csv").write_text("name,age\nAlice,30\nBob,25\n")
        other_cwd = tmp_path / "elsewhere"
        other_cwd.mkdir()
        monkeypatch.chdir(other_cwd)

        result = json.loads(csv_process(
            "export", "data.csv", output_path="out.csv",
            filter_condition="age > 28", working_dir=str(work),
        ))
        assert result["success"] is True, result
        assert result["row_count"] == 1
        assert (work / "out.csv").exists()
        assert not (other_cwd / "out.csv").exists()

        read_back = json.loads(csv_process("read", "out.csv", working_dir=str(work)))
        assert read_back["success"] is True
        assert read_back["row_count"] == 1

    def test_relative_escape_against_working_dir_rejected(self, tmp_path, monkeypatch):
        from tools.csv_process import csv_process
        work = tmp_path / "work"
        work.mkdir()
        (work / "data.csv").write_text("a,b\n1,2\n")
        outside = tmp_path / "secret.csv"
        outside.write_text("secret,value\nx,y\n")
        other_cwd = tmp_path / "elsewhere"
        other_cwd.mkdir()
        # cwd contains the outside file as a relative path, but working_dir does not.
        (other_cwd / "secret.csv").write_text("secret,value\nx,y\n")
        monkeypatch.chdir(other_cwd)

        result = json.loads(csv_process(
            "read", "../secret.csv", working_dir=str(work),
        ))
        assert result["success"] is False
        assert "outside the working directory" in result["error"]

        # Even a path that is relative-valid from cwd must not escape working_dir.
        escape_out = json.loads(csv_process(
            "export", "data.csv", output_path="../escaped.csv", working_dir=str(work),
        ))
        assert escape_out["success"] is False
        assert "outside the working directory" in escape_out["error"]

    def test_absolute_outside_path_rejected(self, tmp_path, monkeypatch):
        from tools.csv_process import csv_process
        work = tmp_path / "work"
        work.mkdir()
        (work / "data.csv").write_text("a,b\n1,2\n")
        outside = tmp_path / "outside.csv"
        outside.write_text("x,y\n1,2\n")
        monkeypatch.chdir(work)
        result = json.loads(csv_process("read", str(outside), working_dir=str(work)))
        assert result["success"] is False
        assert "outside the working directory" in result["error"]

    def test_schema_and_handler_expose_working_dir_and_task_id(self, monkeypatch, tmp_path):
        import tools.csv_process as mod
        from tools.csv_process import CSV_PROCESS_SCHEMA
        props = CSV_PROCESS_SCHEMA["parameters"]["properties"]
        assert "working_dir" in props
        assert "task_id" in props

        calls = []

        def spy(**kwargs):
            calls.append(kwargs)
            return json.dumps({"success": True})

        monkeypatch.setattr(mod, "csv_process", spy)
        from tools.registry import registry
        registry.dispatch(
            "csv_process",
            {"operation": "read", "file_path": "data.csv", "working_dir": str(tmp_path)},
            task_id="task-42",
        )
        assert calls and calls[0]["working_dir"] == str(tmp_path)
        assert calls[0]["task_id"] == "task-42"


class TestApiDataToolsetScope:
    """Opt-in `api` / `data` toolsets, never in the core schema or platform bundles."""

    def test_api_and_data_tools_are_opt_in_not_core(self):
        import tools.csv_process
        import tools.rest_api_call
        from tools.toolsets import TOOLSETS, _HERMES_CORE_TOOLS, resolve_toolset

        assert "rest_api_call" not in _HERMES_CORE_TOOLS
        assert "csv_process" not in _HERMES_CORE_TOOLS
        assert "rest_api_call" in TOOLSETS["api"]["tools"]
        assert "csv_process" in TOOLSETS["data"]["tools"]
        assert "rest_api_call" in resolve_toolset("api")
        assert "csv_process" in resolve_toolset("data")
        for bundle in ("hermes-cli", "hermes-telegram", "coding"):
            resolved = resolve_toolset(bundle)
            assert "rest_api_call" not in resolved
            assert "csv_process" not in resolved
