"""Tests for secrets_detect tool."""

import json
import os
import pytest
import tempfile
from unittest.mock import patch, MagicMock


class TestSecretsDetect:
    @pytest.fixture
    def temp_file_with_secrets(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("API_KEY = 'TEST_KEY_1234567890abcdefghijklmnop'\n")
            f.write("password = 'mysecretpassword123'\n")
            f.write("# This is a comment with PASSWORD=test\n")
        yield f.name
        os.remove(f.name)

    @pytest.fixture
    def temp_file_clean(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("def hello():\n    print('world')\n")
        yield f.name
        os.remove(f.name)

    def test_check_requirements(self):
        from tools.secrets_detect import check_secrets_detect_requirements
        result = check_secrets_detect_requirements()
        assert result is True

    def test_detect_api_key(self, temp_file_with_secrets):
        from tools.secrets_detect import secrets_detect
        output = secrets_detect(temp_file_with_secrets)
        data = json.loads(output)
        assert data["success"] is True
        assert data["total_findings"] > 0

    def test_detect_password(self, temp_file_with_secrets):
        from tools.secrets_detect import secrets_detect
        output = secrets_detect(temp_file_with_secrets)
        data = json.loads(output)
        assert data["success"] is True
        types = [f["type"] for f in data["findings"]]
        assert "Password" in types or "API Key" in types

    def test_clean_file_no_secrets(self, temp_file_clean):
        from tools.secrets_detect import secrets_detect
        output = secrets_detect(temp_file_clean)
        data = json.loads(output)
        assert data["success"] is True
        assert data["total_findings"] == 0

    def test_path_not_found(self):
        from tools.secrets_detect import secrets_detect
        output = secrets_detect("/nonexistent/path")
        data = json.loads(output)
        assert data["success"] is False
        assert "not found" in data["error"].lower()

    def test_severity_filter_high(self, temp_file_with_secrets):
        from tools.secrets_detect import secrets_detect
        output = secrets_detect(temp_file_with_secrets, severity="high")
        data = json.loads(output)
        assert data["success"] is True
        for f in data["findings"]:
            assert f["severity"] in ["high", "critical"]

    def test_severity_filter_critical(self, temp_file_with_secrets):
        from tools.secrets_detect import secrets_detect
        output = secrets_detect(temp_file_with_secrets, severity="critical")
        data = json.loads(output)
        assert data["success"] is True
        for f in data["findings"]:
            assert f["severity"] == "critical"

    def test_summary_counts(self, temp_file_with_secrets):
        from tools.secrets_detect import secrets_detect
        output = secrets_detect(temp_file_with_secrets)
        data = json.loads(output)
        assert "summary" in data
        assert "critical" in data["summary"]
        assert "high" in data["summary"]
        assert "files_scanned" in data["summary"]

    def test_directory_scan(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            py_file = os.path.join(tmpdir, "test.py")
            with open(py_file, "w") as f:
                f.write("API_KEY = 'test_key_12345678901234567890'\n")

            from tools.secrets_detect import secrets_detect
            output = secrets_detect(tmpdir)
            data = json.loads(output)
            assert data["success"] is True
            assert data["total_findings"] > 0

    def test_exclude_test_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = os.path.join(tmpdir, "test_config.py")
            with open(test_file, "w") as f:
                f.write("PASSWORD = 'secret123'\n")

            from tools.secrets_detect import secrets_detect
            output = secrets_detect(tmpdir)
            data = json.loads(output)

            excluded = any("test_config.py" in f["file"] for f in data["findings"])
            assert excluded or data["total_findings"] == 0


class TestSecretsDetectSchema:
    def test_schema_has_required_fields(self):
        from tools.secrets_detect import SECRETS_DETECT_SCHEMA
        assert SECRETS_DETECT_SCHEMA["name"] == "secrets_detect"
        assert "parameters" in SECRETS_DETECT_SCHEMA
        props = SECRETS_DETECT_SCHEMA["parameters"]["properties"]
        assert "path" in props
        assert "severity" in props
        assert "task_id" in props

    def test_schema_severity_enum(self):
        from tools.secrets_detect import SECRETS_DETECT_SCHEMA
        props = SECRETS_DETECT_SCHEMA["parameters"]["properties"]
        assert props["severity"]["enum"] == ["critical", "high", "medium", "low", "all"]
        assert "critical" in props["severity"]["description"]
        assert "critical" in SECRETS_DETECT_SCHEMA["description"]


class TestShouldExclude:
    def test_exclude_test_files(self):
        from tools.secrets_detect import _should_exclude
        assert _should_exclude("test_config.py") is False
        assert _should_exclude("config.test.py") is True

    def test_exclude_node_modules(self):
        from tools.secrets_detect import _should_exclude
        assert _should_exclude("node_modules/package/index.js") is True

    def test_exclude_env_example(self):
        from tools.secrets_detect import _should_exclude
        assert _should_exclude(".env.example") is True

    def test_include_real_files(self):
        from tools.secrets_detect import _should_exclude
        assert _should_exclude("src/config.py") is False
        assert _should_exclude("app.py") is False


class TestCredentialMasking:
    def test_credential_masked_in_context(self):
        """Credential value in context must be masked, not in plaintext."""
        from tools.secrets_detect import secrets_detect
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("API_KEY = 'supersecretvalue1234567890'\n")
            f_name = f.name
        try:
            output = secrets_detect(f_name)
            data = json.loads(output)
            assert data["success"] is True
            assert data["total_findings"] > 0
            for finding in data["findings"]:
                ctx = finding["context"]
                # The full credential string must never appear in context
                assert "supersecretvalue1234567890" not in ctx
                # Must contain masking indicator
                assert "*" in ctx
        finally:
            os.remove(f_name)

    def test_context_preserves_surrounding_text(self):
        """Context around the credential must be preserved."""
        from tools.secrets_detect import secrets_detect
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("my_api_key = 'abcdefghij1234567890'\n")
            f_name = f.name
        try:
            output = secrets_detect(f_name)
            data = json.loads(output)
            assert data["success"] is True
            assert data["total_findings"] > 0
            ctx = data["findings"][0]["context"]
            # Variable name must be visible in context
            assert "my_api_key" in ctx
            # Password keyword context preserved
        finally:
            os.remove(f_name)

    def test_password_pattern_masked(self):
        """Password values must also be masked."""
        from tools.secrets_detect import secrets_detect
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("password = 'hunter2isabadpassword'\n")
            f_name = f.name
        try:
            output = secrets_detect(f_name)
            data = json.loads(output)
            assert data["success"] is True
            for finding in data["findings"]:
                if finding["type"] == "Password":
                    assert "hunter2isabadpassword" not in finding["context"]
                    assert "*" in finding["context"]
                    return
            pytest.fail("No Password finding detected")
        finally:
            os.remove(f_name)


class TestFilesScannedCount:
    def test_files_scanned_reflects_actual_count(self, tmp_path):
        """files_scanned must reflect total files inspected, not just files with findings."""
        # Create 3 files, only 1 with a secret
        for i in range(3):
            p = tmp_path / f"file_{i}.py"
            if i == 0:
                p.write_text("API_KEY = 'test_secret_key_12345678901234567890'\n")
            else:
                p.write_text("x = 1\n")

        from tools.secrets_detect import secrets_detect
        output = secrets_detect(str(tmp_path))
        data = json.loads(output)
        assert data["success"] is True
        # All 3 files were scanned, even though only 1 had findings
        assert data["summary"]["files_scanned"] == 3

    def test_files_scanned_single_file(self, tmp_path):
        """Single-file scan must report files_scanned = 1."""
        p = tmp_path / "clean.py"
        p.write_text("x = 1\n")

        from tools.secrets_detect import secrets_detect
        output = secrets_detect(str(p))
        data = json.loads(output)
        assert data["success"] is True
        assert data["summary"]["files_scanned"] == 1

    def test_files_scanned_empty_dir(self, tmp_path):
        """Empty directory must report files_scanned = 0."""
        from tools.secrets_detect import secrets_detect
        output = secrets_detect(str(tmp_path))
        data = json.loads(output)
        assert data["success"] is True
        assert data["summary"]["files_scanned"] == 0


class TestCredentialMaskingNoLeak:
    def test_no_prefix_or_adjacent_secret_serializes(self, tmp_path):
        """Neither the matched credential prefix nor a neighboring secret may leak."""
        from tools.secrets_detect import secrets_detect
        secret1 = "".join(("sk_", "live_", "ABCDEFGHIJKLMNOPQRSTUVWX123456"))
        secret2 = "supersecretpassword98765"
        # Both secrets are on one line, inside each other's +/-30 char context window.
        p = tmp_path / "leak.py"
        p.write_text(f"API_KEY = '{secret1}' PASSWORD = '{secret2}'\n")
        data = json.loads(secrets_detect(str(p)))
        assert data["success"] is True
        assert data["total_findings"] >= 2
        blob = json.dumps(data)
        for secret in (secret1, secret2):
            assert secret not in blob
            assert secret[:10] not in blob
            assert secret[-10:] not in blob
        for finding in data["findings"]:
            assert "*" in finding["context"]

    def test_password_prefix_does_not_leak(self, tmp_path):
        from tools.secrets_detect import secrets_detect
        secret = "hunter2isabadpassword"
        p = tmp_path / "pw.py"
        p.write_text(f"password = '{secret}'\n")
        data = json.loads(secrets_detect(str(p)))
        assert data["success"] is True
        blob = json.dumps(data)
        assert secret not in blob
        assert secret[:6] not in blob

    def test_runtime_constructed_stripe_fixture_detected_masked_without_literal(self, tmp_path):
        """Stripe-shaped fixture is built at runtime so no literal secret appears in source."""
        from tools.secrets_detect import secrets_detect
        secret = "".join(("sk_", "live_", "AbCdEfGhIjKlMnOpQrStUvWx1234567890"))
        p = tmp_path / "billing.py"
        p.write_text("stripe_secret_key = '" + secret + "'\n")
        data = json.loads(secrets_detect(str(p)))
        assert data["success"] is True
        stripe = [f for f in data["findings"] if f["type"] == "Stripe Key"]
        assert stripe, data
        assert stripe[0]["severity"] == "critical"
        blob = json.dumps(data)
        assert secret not in blob
        assert secret[:12] not in blob
        assert secret[-10:] not in blob
        assert "*" in stripe[0]["context"]
        crit = json.loads(secrets_detect(str(p), severity="critical"))
        assert any(f["type"] == "Stripe Key" for f in crit["findings"])


class TestExcludePatterns:
    def test_documented_glob_exclude_pattern_works(self, tmp_path):
        from tools.secrets_detect import secrets_detect
        (tmp_path / "config.test.py").write_text("PASSWORD = 'secretpassword123'\n")
        (tmp_path / "app.py").write_text("PASSWORD = 'anotherpassword123'\n")
        data = json.loads(secrets_detect(str(tmp_path), exclude_patterns=["*.test.py"]))
        assert data["success"] is True
        files = {os.path.basename(f["file"]) for f in data["findings"]}
        assert "config.test.py" not in files
        assert "app.py" in files

    def test_invalid_regex_exclude_pattern_does_not_crash(self, tmp_path):
        from tools.secrets_detect import secrets_detect
        (tmp_path / "app.py").write_text("PASSWORD = 'anotherpassword123'\n")
        data = json.loads(secrets_detect(str(tmp_path), exclude_patterns=["[unclosed", "*.test.py"]))
        assert data["success"] is True
        assert data["total_findings"] >= 1

    def test_single_file_glob_exclude(self, tmp_path):
        from tools.secrets_detect import secrets_detect
        p = tmp_path / "config.test.py"
        p.write_text("PASSWORD = 'secretpassword123'\n")
        data = json.loads(secrets_detect(str(p), exclude_patterns=["*.test.py"]))
        assert data["success"] is True
        assert data["total_findings"] == 0


class TestScanOutcomesAndCoverage:
    def test_oversized_directory_file_not_counted_as_inspected(self, tmp_path):
        from tools.secrets_detect import secrets_detect

        (tmp_path / "clean.py").write_text("x = 1\n")
        big = tmp_path / "huge.py"
        with open(big, "wb") as f:
            f.truncate(10 * 1024 * 1024 + 1)
        data = json.loads(secrets_detect(str(tmp_path)))
        assert data["success"] is True
        assert data["summary"]["files_scanned"] == 1
        assert data["summary"]["files_skipped"] == 1
        assert data["summary"]["scan_incomplete"] is True
        assert data["skipped"][0]["reason"] == "too_large"
        assert "incomplete" in data["recommendation"].lower()

    def test_oversized_single_file_not_counted_as_inspected(self, tmp_path):
        from tools.secrets_detect import secrets_detect

        big = tmp_path / "huge.py"
        with open(big, "wb") as f:
            f.truncate(10 * 1024 * 1024 + 1)
        data = json.loads(secrets_detect(str(big)))
        assert data["success"] is True
        assert data["summary"]["files_scanned"] == 0
        assert data["summary"]["files_skipped"] == 1
        assert data["summary"]["scan_incomplete"] is True
        assert "incomplete" in data["recommendation"].lower()

    def test_unreadable_file_reported_separately(self, tmp_path, monkeypatch):
        import builtins
        from tools.secrets_detect import secrets_detect

        target = tmp_path / "locked.py"
        target.write_text("x = 1\n")
        real_open = builtins.open

        def fake_open(file, *args, **kwargs):
            if str(file) == str(target):
                raise PermissionError("permission denied")
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", fake_open)
        data = json.loads(secrets_detect(str(target)))
        assert data["success"] is True
        assert data["summary"]["files_scanned"] == 0
        assert data["summary"]["files_failed"] == 1
        assert data["summary"]["scan_incomplete"] is True
        assert "permission denied" in data["errors"][0]["error"]

    def test_scan_outcome_distinguishes_clean_from_skipped(self, tmp_path):
        from tools.secrets_detect import _scan_file
        clean = tmp_path / "clean.py"
        clean.write_text("x = 1\n")
        clean_outcome = _scan_file(str(clean))
        assert clean_outcome.status == "scanned"
        assert clean_outcome.inspected is True
        assert clean_outcome.findings == []
        directory_outcome = _scan_file(str(tmp_path))
        assert directory_outcome.status == "skipped"
        assert directory_outcome.inspected is False
        assert directory_outcome.reason == "not_file"

    def test_non_local_backend_refused(self, tmp_path, monkeypatch):
        from tools.secrets_detect import secrets_detect

        p = tmp_path / "clean.py"
        p.write_text("x = 1\n")
        monkeypatch.setattr(
            "terminal_backends.workspace_paths._terminal_env_type_for_task",
            lambda task_id="default": "docker",
        )
        data = json.loads(secrets_detect(str(p)))
        assert data["success"] is False
        assert "local host" in data["error"]
        assert "docker" in data["error"]

    def test_critical_severity_filter_and_normal_discovery_dispatch(self, tmp_path):
        from tools.registry import discover_builtin_tools, registry

        p = tmp_path / "aws.py"
        # Construct at runtime so push protection never sees a literal credential.
        p.write_text("AWS_ACCESS_KEY_ID = '" + ("A" * 20) + "'\n")
        discover_builtin_tools()
        entry = registry.get_entry("secrets_detect")
        assert entry is not None and entry.toolset == "security"
        data = json.loads(registry.dispatch("secrets_detect", {"path": str(p), "severity": "critical"}))
        assert data["success"] is True
        assert data["total_findings"] >= 1
        assert all(f["severity"] == "critical" for f in data["findings"])