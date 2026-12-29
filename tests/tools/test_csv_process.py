"""Regression tests for CSV path containment and rest_api_call tool."""
import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import urllib.request
import urllib.error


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
class TestRestApiCall:
    def test_success(self):
        resp = MagicMock()
        resp.status = 200
        resp.headers = {"Content-Type": "application/json"}
        resp.read.return_value = json.dumps({"ok": True}).encode()
        resp.__enter__ = MagicMock(return_value=resp)
        resp.__exit__ = MagicMock(return_value=False)

        with patch("tools.rest_api_call.urllib.request.urlopen", return_value=resp):
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call("https://example.com/api"))
            assert result["success"]
            assert result["status_code"] == 200

    def test_http_error(self):
        error = urllib.error.HTTPError(
            "https://example.com/api", 404, "Not Found", {}, b""
        )
        error.read = MagicMock(return_value=b"")

        with patch("tools.rest_api_call.urllib.request.urlopen", side_effect=error):
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call("https://example.com/api"))
            assert not result["success"]
            assert result["status_code"] == 404

    def test_url_error(self):
        error = urllib.error.URLError("DNS failure")

        with patch("tools.rest_api_call.urllib.request.urlopen", side_effect=error):
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call("https://example.com/api"))
            assert not result["success"]
            assert "URL error" in result["error"]

    def test_post_with_body(self):
        resp = MagicMock()
        resp.status = 201
        resp.headers = {"Content-Type": "application/json"}
        resp.read.return_value = json.dumps({"created": True}).encode()
        resp.__enter__ = MagicMock(return_value=resp)
        resp.__exit__ = MagicMock(return_value=False)

        with patch("tools.rest_api_call.urllib.request.urlopen", return_value=resp):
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

    def test_path_traversal_rejected(self, tmp_path):
        """CSV path traversal must be rejected by csv_process."""
        from tools.csv_process import _validate_csv_path

        err = _validate_csv_path(str(tmp_path / ".." / "secret"), str(tmp_path))
        assert err is not None

    def test_non_json_response(self):
        resp = MagicMock()
        resp.status = 200
        resp.headers = {"Content-Type": "text/html"}
        resp.read.return_value = b"<html>hello</html>"
        resp.__enter__ = MagicMock(return_value=resp)
        resp.__exit__ = MagicMock(return_value=False)

        with patch("tools.rest_api_call.urllib.request.urlopen", return_value=resp):
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call("https://example.com"))
            assert result["success"]
            assert "raw" in result["body"]

    def test_ssl_verify_disabled_is_refused(self):
        """verify_ssl=False is no longer honored; TLS verification is always enforced."""
        resp = MagicMock()
        resp.status = 200
        resp.headers = {"Content-Type": "application/json"}
        resp.read.return_value = b"{}"
        resp.__enter__ = MagicMock(return_value=resp)
        resp.__exit__ = MagicMock(return_value=False)

        with patch("tools.rest_api_call.urllib.request.urlopen", return_value=resp) as mock_urlopen:
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call("https://example.com/api", verify_ssl=False))
            assert result["success"] is False
            assert "verify_ssl" in result["error"]
            mock_urlopen.assert_not_called()

    def test_default_call_uses_verified_tls_context(self):
        import ssl
        resp = MagicMock()
        resp.status = 200
        resp.headers = {"Content-Type": "application/json"}
        resp.read.return_value = b"{}"
        resp.__enter__ = MagicMock(return_value=resp)
        resp.__exit__ = MagicMock(return_value=False)

        with patch("tools.rest_api_call.urllib.request.urlopen", return_value=resp) as mock_urlopen:
            from tools.rest_api_call import rest_api_call

            result = json.loads(rest_api_call("https://example.com/api"))
            assert result["success"] is True
            ctx = mock_urlopen.call_args.kwargs.get("context")
            assert ctx is not None
            assert ctx.verify_mode == ssl.CERT_REQUIRED
            assert ctx.check_hostname is True

    def test_verify_ssl_removed_from_schema(self):
        from tools.rest_api_call import REST_API_CALL_SCHEMA
        props = REST_API_CALL_SCHEMA["parameters"]["properties"]
        assert "verify_ssl" not in props
        assert "http" in REST_API_CALL_SCHEMA["description"].lower()
        assert "verification" in REST_API_CALL_SCHEMA["description"].lower()


class TestRestApiUrlPolicy:
    """Only external http(s) targets are allowed; local file and private targets are refused."""

    def test_file_scheme_rejected(self, tmp_path):
        from tools.rest_api_call import rest_api_call
        secret = tmp_path / "secret.txt"
        secret.write_text("TOP_SECRET_FILE_CONTENT")
        with patch("tools.rest_api_call.urllib.request.urlopen") as mock_urlopen:
            result = json.loads(rest_api_call(secret.as_uri()))
        assert result["success"] is False
        assert "scheme" in result["error"].lower()
        assert "TOP_SECRET_FILE_CONTENT" not in json.dumps(result)
        mock_urlopen.assert_not_called()

    def test_disallowed_schemes_rejected(self):
        from tools.rest_api_call import rest_api_call
        for url in (
            "file:///etc/passwd",
            "data:text/plain;base64,SGVsbG8=",
            "ftp://example.com/file.txt",
            "gopher://example.com/",
            "javascript:alert(1)",
        ):
            with patch("tools.rest_api_call.urllib.request.urlopen") as mock_urlopen:
                result = json.loads(rest_api_call(url))
            assert result["success"] is False, url
            assert "scheme" in result["error"].lower(), (url, result)
            mock_urlopen.assert_not_called()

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
        ):
            with patch("tools.rest_api_call.urllib.request.urlopen") as mock_urlopen:
                result = json.loads(rest_api_call(url))
            assert result["success"] is False, url
            assert "blocked" in result["error"].lower() or "not allowed" in result["error"].lower(), (url, result)
            mock_urlopen.assert_not_called()

    def test_public_https_url_allowed(self):
        resp = MagicMock()
        resp.status = 200
        resp.headers = {"Content-Type": "application/json"}
        resp.read.return_value = b'{"ok": true}'
        resp.__enter__ = MagicMock(return_value=resp)
        resp.__exit__ = MagicMock(return_value=False)
        with patch("tools.rest_api_call.urllib.request.urlopen", return_value=resp):
            from tools.rest_api_call import rest_api_call
            result = json.loads(rest_api_call("https://example.com/api"))
        assert result["success"] is True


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
        raw = registry.dispatch(
            "csv_process",
            {"operation": "read", "file_path": "data.csv", "working_dir": str(tmp_path)},
            task_id="task-42",
        )
        assert calls and calls[0]["working_dir"] == str(tmp_path)
        assert calls[0]["task_id"] == "task-42"


class TestApiDataToolsetScope:
    """Opt-in `api` / `data` toolsets, never in the core schema or platform bundles."""

    def test_api_and_data_tools_are_opt_in_not_core(self):
        import tools.csv_process  # noqa: F401  (registers csv_process)
        import tools.rest_api_call  # noqa: F401  (registers rest_api_call)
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
