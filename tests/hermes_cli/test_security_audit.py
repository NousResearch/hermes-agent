"""Unit tests for hermes_cli.security_audit — parsers + OSV plumbing.

These never hit the live OSV API; HTTP is monkeypatched. The live-call path
is exercised in the E2E test embedded in PR validation, not here.
"""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_cli import security_audit as sa


# ─── Parsers ──────────────────────────────────────────────────────────────────


class TestRequirementsParser:
    def test_extracts_pinned_versions(self):
        text = "requests==2.20.0\nflask==2.0.1\n"
        assert sa._parse_requirements(text) == [
            ("requests", "2.20.0"),
            ("flask", "2.0.1"),
        ]

    def test_skips_comments_and_options(self):
        text = "# comment\n-r other.txt\n--index-url https://x\nflask==2.0.1\n"
        assert sa._parse_requirements(text) == [("flask", "2.0.1")]




class TestMCPComponentExtraction:
    def test_npx_scoped_pinned(self):
        comp = sa._extract_mcp_component(
            "fs", "npx", ["-y", "@modelcontextprotocol/server-filesystem@0.5.0"]
        )
        assert comp == sa.Component(
            name="@modelcontextprotocol/server-filesystem",
            version="0.5.0",
            ecosystem="npm",
            source="mcp:fs",
        )



    def test_empty_args(self):
        assert sa._extract_mcp_component("x", "npx", []) is None


# ─── Plugin discovery ─────────────────────────────────────────────────────────


class TestPluginDiscovery:
    def test_reads_requirements_txt(self, tmp_path: Path):
        plugin = tmp_path / "plugins" / "myplugin"
        plugin.mkdir(parents=True)
        (plugin / "requirements.txt").write_text("requests==2.20.0\n")
        components = sa._discover_plugins(tmp_path)
        assert len(components) == 1
        assert components[0].name == "requests"
        assert components[0].source == "plugin:myplugin"

    def test_skips_when_no_plugins_dir(self, tmp_path: Path):
        assert sa._discover_plugins(tmp_path) == []


# ─── OSV severity extraction ──────────────────────────────────────────────────


class TestSeverityExtraction:
    def test_database_specific_severity(self):
        rec = {"database_specific": {"severity": "HIGH"}}
        assert sa._osv_severity_from_record(rec) == "HIGH"


    def test_fixed_versions_extracted_and_deduped(self):
        rec = {
            "affected": [
                {
                    "ranges": [
                        {
                            "events": [
                                {"introduced": "0"},
                                {"fixed": "2.0.0"},
                            ]
                        }
                    ]
                },
                {"ranges": [{"events": [{"fixed": "2.0.0"}, {"fixed": "1.9.5"}]}]},
            ]
        }
        assert sa._osv_fixed_versions(rec) == ["2.0.0", "1.9.5"]


# ─── End-to-end orchestration with mocked OSV ─────────────────────────────────


class TestVenvDiscovery:
    """Regression: source/PM installs carry hermes-agent 0.0.0, which matches every advisory."""

    def _versions(self, monkeypatch, base_version):
        from hermes_cli import version_info

        dists = [SimpleNamespace(metadata={"Name": n}, version="0.0.0") for n in ("hermes_agent", "requests")]
        monkeypatch.setattr("importlib.metadata.distributions", lambda: dists)
        info = version_info.VersionInfo(
            base_version=base_version, derived_version=base_version, distance=None, commit="abc", branch=None, source="build"
        )
        monkeypatch.setattr(version_info, "get_version_info", lambda: info)
        return {c.name: c.version for c in sa._discover_venv()}

    def test_placeholder_agent_version_resolves_to_running_release(self, monkeypatch):
        versions = self._versions(monkeypatch, "0.21.5")
        assert versions["hermes_agent"] == "0.21.5"
        assert versions["requests"] == "0.0.0"  # only the agent's own placeholder is rewritten

    def test_unknown_release_skips_placeholder(self, monkeypatch):
        assert self._versions(monkeypatch, "unknown") == {"requests": "0.0.0"}


class TestRunAudit:

    def test_findings_sorted_by_severity_desc(self, tmp_path: Path):
        plugin = tmp_path / "plugins" / "p"
        plugin.mkdir(parents=True)
        (plugin / "requirements.txt").write_text("alpha==1.0.0\nbeta==2.0.0\n")

        def fake_batch(comps):
            return {
                comps[0]: ["LOW-1"],
                comps[1]: ["CRIT-1"],
            }

        def fake_details(ids):
            return {
                "LOW-1": sa.Vulnerability(osv_id="LOW-1", severity="LOW", summary="low"),
                "CRIT-1": sa.Vulnerability(osv_id="CRIT-1", severity="CRITICAL", summary="crit"),
            }

        with patch.object(sa, "_osv_query_batch", side_effect=fake_batch), \
             patch.object(sa, "_osv_fetch_details", side_effect=fake_details):
            findings = sa.run_audit(
                skip_venv=True, skip_plugins=False, skip_mcp=True, hermes_home=tmp_path
            )
        assert len(findings) == 2
        # CRITICAL must come first
        assert findings[0].vuln.osv_id == "CRIT-1"
        assert findings[1].vuln.osv_id == "LOW-1"


# ─── CLI subcommand exit codes ────────────────────────────────────────────────


class TestExitCodes:
    def _build_args(self, **kwargs):
        import argparse

        defaults = {
            "skip_venv": True,
            "skip_plugins": True,
            "skip_mcp": True,
            "json": False,
            "fail_on": "critical",
        }
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)





    def test_unknown_fail_on_value_exits_two(self, tmp_path: Path, monkeypatch, capsys):
        monkeypatch.setattr(sa, "get_hermes_home", lambda: str(tmp_path))
        code = sa.cmd_security_audit(self._build_args(fail_on="garbage"))
        assert code == 2
        err = capsys.readouterr().err
        assert "fail-on" in err.lower()

    def test_json_output_shape(self, tmp_path: Path, monkeypatch, capsys):
        monkeypatch.setattr(sa, "get_hermes_home", lambda: str(tmp_path))
        fake_comp = sa.Component(
            name="pkg", version="1.0", ecosystem="PyPI", source="venv"
        )
        monkeypatch.setattr(sa, "_discover_venv", lambda: [fake_comp])
        monkeypatch.setattr(
            sa, "_osv_query_batch", lambda comps: {fake_comp: ["X-1"]}
        )
        monkeypatch.setattr(
            sa,
            "_osv_fetch_details",
            lambda ids: {
                "X-1": sa.Vulnerability(
                    osv_id="X-1",
                    severity="HIGH",
                    summary="bad",
                    fixed_versions=["1.1"],
                )
            },
        )
        sa.cmd_security_audit(
            self._build_args(skip_venv=False, json=True, fail_on="critical")
        )
        payload = capsys.readouterr().out
        # The bitwarden banner can leak above the json; pick the first { line.
        lines = payload.splitlines()
        json_start = next(i for i, l in enumerate(lines) if l.startswith("{"))
        data = json.loads("\n".join(lines[json_start:]))
        assert data["finding_count"] == 1
        assert data["findings"][0]["severity"] == "HIGH"
        assert data["findings"][0]["fixed_versions"] == ["1.1"]


# ─── Detail-lookup failure handling ───────────────────────────────────────────


def _http_error(code: int, vid: str = "GHSA-xxxx-yyyy-zzzz") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        sa.OSV_VULN_URL.format(vid=vid), code, "simulated", None, None
    )


class TestDetailLookupFailureIsLoud:
    """A failed OSV *detail* lookup must fail the audit, not silently downgrade the finding."""

    def test_detail_http_error_raises_instead_of_returning_unknown(self):
        with patch.object(sa, "_http_json", side_effect=urllib.error.URLError("simulated OSV 503")):
            with pytest.raises(RuntimeError) as excinfo:
                sa._osv_fetch_details(["GHSA-xxxx-yyyy-zzzz"])
        assert "OSV detail query failed for GHSA-xxxx-yyyy-zzzz" in str(excinfo.value)

    def test_detail_timeout_raises_instead_of_returning_unknown(self):
        with patch.object(sa, "_http_json", side_effect=TimeoutError("timed out")):
            with pytest.raises(RuntimeError):
                sa._osv_fetch_details(["GHSA-xxxx-yyyy-zzzz"])

    def test_detail_http_500_still_raises(self):
        with patch.object(sa, "_http_json", side_effect=_http_error(500)):
            with pytest.raises(RuntimeError):
                sa._osv_fetch_details(["GHSA-xxxx-yyyy-zzzz"])

    def test_detail_http_404_degrades_to_unknown(self):
        with patch.object(sa, "_http_json", side_effect=_http_error(404)):
            details = sa._osv_fetch_details(["GHSA-xxxx-yyyy-zzzz"])
        vuln = details["GHSA-xxxx-yyyy-zzzz"]
        assert vuln.severity == "UNKNOWN"
        assert vuln.fixed_versions == []

    def test_detail_http_404_does_not_abort_the_audit(self):
        def fake_http_json(url, payload=None):
            if url.endswith("GHSA-gone-0000-0000"):
                raise _http_error(404, vid="GHSA-gone-0000-0000")
            return {"database_specific": {"severity": "HIGH"}, "summary": "bad"}

        with patch.object(sa, "_http_json", side_effect=fake_http_json):
            details = sa._osv_fetch_details(["GHSA-gone-0000-0000", "GHSA-live-1111-2222"])
        assert details["GHSA-gone-0000-0000"].severity == "UNKNOWN"
        assert details["GHSA-live-1111-2222"].severity == "HIGH"

    def test_cmd_exits_two_when_detail_lookup_fails(self, tmp_path: Path, monkeypatch, capsys):
        monkeypatch.setattr(sa, "get_hermes_home", lambda: str(tmp_path))
        fake_comp = sa.Component(name="pillow", version="9.0.0", ecosystem="PyPI", source="venv")
        monkeypatch.setattr(sa, "_discover_components", lambda **kwargs: [fake_comp])
        monkeypatch.setattr(sa, "_osv_query_batch", lambda comps: {fake_comp: ["GHSA-high-1"]})
        with patch.object(sa, "_http_json", side_effect=urllib.error.URLError("simulated OSV 503")):
            code = sa.cmd_security_audit(
                sa.argparse.Namespace(
                    skip_venv=False, skip_plugins=True, skip_mcp=True, json=False, fail_on="high"
                )
            )
        assert code == 2
        assert "audit failed" in capsys.readouterr().err
