"""``hermes.config.off_default``: once a day, the shipped setting paths a profile changed from default.

* Only ``DEFAULT_CONFIG`` key paths leave, never a value: a user-named entry under a shipped empty
  section (a custom provider) reports as that section's path, keys Hermes does not ship are skipped,
  and so are bookkeeping keys Hermes writes itself (``onboarding``, ``telemetry``). The contract
  refuses any other ``setting`` string.
* A value equal to the default (``"yes"`` for ``True``) or a ``${VAR}`` template is not reported; a
  value Hermes itself once wrote there (an older build's dumped default) reads ``former_default``.
* Each row counts at most once per day, and the rows package against the v4 schema.
"""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

import hermes_yaml
from hermes_cli import lifecycle
from hermes_cli.observability import relay_shared_metrics, shared_metrics
from hermes_cli.observability import shared_metrics_contract as contract
from hermes_cli.observability.shared_metrics import SharedMetricsStore
from hermes_cli.observability.shared_metrics_config_off_default import off_default_settings
from tests.hermes_cli import test_relay_shared_metrics_runtime as runtime_tests

direct_runtime = runtime_tests.direct_runtime

SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "hermes_cli" / "observability" / "schemas"
    / "hermes.shared_metrics.v4.schema.json"
)
RESOURCE = {"architecture": "x86_64", "hermes_version": "test", "install_method": "git", "os_family": "linux"}
CONFIG = {
    "telemetry": {"shared_metrics": {"enabled": True, "send": True}},
    "onboarding": {"seen": {"tips": True}},
    "compression": {"enabled": "no", "threshold": 0.5},  # threshold equals the shipped default
    "display": {"show_reasoning": "yes", "personality": "secret-persona"},
    "approvals": {"mode": "manual"},  # an older build's dumped default
    "agent": {"max_turns": 7},
    "terminal": {"cwd": "${HOME}/private-project"},
    "providers": {"acme-internal": {"base_url": "https://llm.acme.internal/v1"}},
    "not_a_shipped_root": {"secret_value": "sk-should-never-leave"},
}
EXPECTED = {
    ("agent.max_turns", "custom"), ("approvals.mode", "former_default"), ("compression.enabled", "custom"),
    ("display.personality", "custom"), ("providers", "custom"),
}


def test_the_daily_snapshot_names_only_changed_shipped_settings(direct_runtime, tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_cli.config.read_raw_config_readonly", lambda: CONFIG)
    lifecycle.invoke_hook("pre_llm_call", session_id="s1", task_id="t1", platform="cli")
    relay_shared_metrics.finish_task_run(session_id="s1", task_id="t1", platform="cli", result={"completed": True})
    lifecycle.finalize_session(session_id="s1")

    stored = runtime_tests._stored_counters(tmp_path)
    assert {(row["setting"], row["origin"]) for row in stored[contract.CONFIG_OFF_DEFAULT_METRIC]} == EXPECTED
    serialized = json.dumps(stored)
    for private in ("secret-persona", "acme", "private-project", "sk-should-never-leave", "not_a_shipped", "manual"):
        assert private not in serialized
    for unshipped in ("bob@acme.com", "acme-internal", "providers.acme-internal"):
        assert not contract.counter_dimensions_are_valid(
            contract.CONFIG_OFF_DEFAULT_METRIC, {"origin": "custom", "setting": unshipped})
    # The unchanged install template is Hermes-written; an explicit empty fallback list (default null) is a choice.
    template = hermes_yaml.safe_load((Path(__file__).resolve().parents[2] / "cli-config.yaml.example").read_text(
        encoding="utf-8-sig"))
    assert {row["origin"] for row in off_default_settings(template)} <= {"former_default"}
    assert off_default_settings({"delegation": {"fallback_providers": []}}) == [
        {"origin": "custom", "setting": "delegation.fallback_providers"}]


def test_each_setting_counts_once_a_day_and_packages_against_the_v4_schema(tmp_path, monkeypatch):
    jsonschema = pytest.importorskip("jsonschema")
    store = SharedMetricsStore(tmp_path / "metrics.sqlite3", tmp_path / "outbox")
    for setting in ("agent.max_turns", "agent.max_turns", "compression.enabled"):
        store.record_counter_once_per_day(
            contract.CONFIG_OFF_DEFAULT_METRIC, {"origin": "custom", "setting": setting}, RESOURCE)
    # A clock set ahead and then corrected records again at once, still once a day.
    real_now = shared_metrics._utc_now
    clock = {"now": real_now() + timedelta(days=3)}
    monkeypatch.setattr(shared_metrics, "_utc_now", lambda: clock["now"])
    dims = {"origin": "custom", "setting": "display.personality"}
    assert store.record_counter_once_per_day(contract.CONFIG_OFF_DEFAULT_METRIC, dims, RESOURCE) is True
    clock["now"] = real_now()
    assert store.record_counter_once_per_day(contract.CONFIG_OFF_DEFAULT_METRIC, dims, RESOURCE) is True
    assert store.record_counter_once_per_day(contract.CONFIG_OFF_DEFAULT_METRIC, dims, RESOURCE) is False
    monkeypatch.setattr(shared_metrics, "_utc_now", real_now)
    [package_path] = [p for p in store.create_and_export_package()
                      if json.loads(p.read_text(encoding="utf-8-sig"))["period_start"].startswith(
                          real_now().date().isoformat())]
    package = json.loads(package_path.read_text(encoding="utf-8-sig"))
    jsonschema.Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8-sig"))).validate(package)
    rows = [m for m in package["metrics"] if m["name"] == contract.CONFIG_OFF_DEFAULT_METRIC]
    assert sorted((m["dimensions"]["setting"], m["value"]) for m in rows) == [
        ("agent.max_turns", 1), ("compression.enabled", 1), ("display.personality", 1),
    ]
