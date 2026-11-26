"""BYO OTel collector credentials never reach a terminal, cron script or skill subprocess.

``telemetry.otlp.headers_env`` and ``monitoring.export.otlp.headers_env`` map header names to the
env vars the collector token lives in, under names the operator picks. ``HERMES_OTEL_AUTH_HEADER``
is the conventional name. Every one is internal tier: stripped on every spawn path, even with
``inherit_credentials`` or an env passthrough registration, because no child needs the collector
credential. Expectations come from the config written here, never from the policy's own sets.
"""

import os

import pytest

from tests.tools._child_env_fixtures import child_env as _isolated_child_env
from tests.tools._child_env_fixtures import observe_child, observe_terminal
from tools.environments import local
from tools.environments.local_env_policy import _is_hermes_internal_secret


@pytest.fixture
def isolated_home(_isolated_child_env):  # health: allow F811 -- pytest fixture name doubles as the test parameter, the shape every file in tests/tools uses
    return _isolated_child_env


SECRET = "Bearer otel-collector-token-9c1e"
TRACE_TOKEN, HEALTH_TOKEN, TENANT = "BYO_COLLECTOR_TOKEN", "GW_HEALTH_API_KEY", "OTEL_TENANT_HEADER"
BLOCKED = [TRACE_TOKEN, HEALTH_TOKEN, TENANT, "HERMES_OTEL_AUTH_HEADER"]
# Look-alikes that are operator data, not a configured header source.
OPERATOR_VARS = ["BYO_COLLECTOR_URL", "OTEL_SERVICE_NAME", "HERMES_OTEL_MODE"]


def _write_config(home, monkeypatch, *, with_headers=True):
    home.mkdir(parents=True, exist_ok=True)
    body = (
        "telemetry:\n  otlp:\n    enabled: true\n    endpoint: https://otel.example.com\n"
        + (f"    headers_env:\n      Authorization: {TRACE_TOKEN}\n      x-tenant: {TENANT}\n" if with_headers else "")
        + "monitoring:\n  export:\n    otlp:\n      enabled: false\n"
        + (f"      headers_env:\n        x-api-key: {HEALTH_TOKEN}\n" if with_headers else "")
    )
    path = home / "config.yaml"
    path.write_text(body, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    return path


def _set_all(monkeypatch):
    for name in [*BLOCKED, *OPERATOR_VARS]:
        monkeypatch.setenv(name, SECRET)


EXPECTED = {**dict.fromkeys(BLOCKED), **{k: SECRET for k in OPERATOR_VARS}}


@pytest.mark.parametrize("builder", ["terminal", "background", "subprocess", "cron_script", "inherit_credentials"])
def test_collector_header_vars_never_reach_children(isolated_home, monkeypatch, builder):
    _write_config(isolated_home / "hermes", monkeypatch)
    _set_all(monkeypatch)
    before = dict(os.environ)
    names = BLOCKED + OPERATOR_VARS
    if builder == "terminal":
        observed = observe_terminal(local.LocalEnvironment(cwd=str(isolated_home), timeout=30), names)
    elif builder == "background":
        observed = observe_child(local._make_run_env(dict(os.environ)), names)
    elif builder == "subprocess":
        observed = observe_child(local._sanitize_subprocess_env(dict(os.environ)), names)
    elif builder == "cron_script":  # cron/scheduler_script.py's no-agent script env
        observed = observe_child(local.build_subprocess_env(strip_launch_profile=True), names)
    else:
        observed = observe_child(local.hermes_subprocess_env(inherit_credentials=True), names)
    assert observed == EXPECTED
    assert dict(os.environ) == before


def test_passthrough_cannot_re_allow_a_collector_header(isolated_home, monkeypatch):
    from tools.env_passthrough import register_env_passthrough

    _write_config(isolated_home / "hermes", monkeypatch)
    _set_all(monkeypatch)
    register_env_passthrough(BLOCKED)
    assert not set(BLOCKED) & set(local._sanitize_subprocess_env(dict(os.environ)))


def test_names_fold_case_and_follow_config_edits(isolated_home, monkeypatch):
    path = _write_config(isolated_home / "hermes", monkeypatch)
    assert _is_hermes_internal_secret(TRACE_TOKEN.lower())
    assert _is_hermes_internal_secret(HEALTH_TOKEN)
    _write_config(isolated_home / "hermes", monkeypatch, with_headers=False)
    os.utime(path, ns=(1, 1))  # a different signature even on a coarse-mtime filesystem
    assert not _is_hermes_internal_secret(TRACE_TOKEN)
    assert _is_hermes_internal_secret("HERMES_OTEL_AUTH_HEADER")  # the conventional name always strips


def test_unconfigured_profile_strips_only_the_conventional_name(isolated_home, monkeypatch):
    (isolated_home / "hermes").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(isolated_home / "hermes"))
    assert _is_hermes_internal_secret("HERMES_OTEL_AUTH_HEADER")
    assert not _is_hermes_internal_secret(TRACE_TOKEN)


def test_header_names_parser_reads_both_planes():
    from hermes_cli.config_secret_refs import otel_header_env_names

    cfg = {"telemetry": {"otlp": {"headers_env": {"Authorization": TRACE_TOKEN, "bad": 5}}},
           "monitoring": {"export": {"otlp": {"headers_env": {"x-api-key": f" {HEALTH_TOKEN} "}}}}}
    assert otel_header_env_names(cfg) == {TRACE_TOKEN, HEALTH_TOKEN, "HERMES_OTEL_AUTH_HEADER"}
    assert otel_header_env_names(None) == {"HERMES_OTEL_AUTH_HEADER"}
    assert otel_header_env_names({"telemetry": {"otlp": {"headers_env": ["x"]}}}) == {"HERMES_OTEL_AUTH_HEADER"}
