"""BYO OTel collector credentials never reach a terminal, cron script or skill subprocess.

``telemetry.otlp.headers_env`` and ``monitoring.export.otlp.headers_env`` map header names to the
env vars the collector token lives in, under names the operator picks. ``HERMES_OTEL_AUTH_HEADER``
is the conventional name, ``OTEL_EXPORTER_OTLP_HEADERS`` the standard one Portal's Secrets Plane
fills, and ``HERMES_OTLP_HEADER_<n>`` the names Relay reads adopted standard headers from. Once a
plane is enabled (or Relay adopted the standard headers) every one is internal tier: stripped on
every spawn path, even with ``inherit_credentials`` or an env passthrough registration, because no
child needs the collector credential. On an unconfigured profile the conventional and standard names
are the user's own and reach children unchanged (identical to a Hermes without OTel export).
Expectations come from the config written here, never from the policy's own sets.
"""

import os

import pytest

from tests.tools._child_env_fixtures import child_env as _isolated_child_env
from tests.tools._child_env_fixtures import observe_child, observe_terminal
from terminal_backends import local
from terminal_backends.local_env_policy import _is_hermes_internal_secret


@pytest.fixture
def isolated_home(_isolated_child_env):  # health: allow F811 -- pytest fixture name doubles as the test parameter, the shape every file in tests/tools uses
    return _isolated_child_env


SECRET = "Bearer otel-collector-token-9c1e"
TRACE_TOKEN, HEALTH_TOKEN, TENANT = "BYO_COLLECTOR_TOKEN", "GW_HEALTH_API_KEY", "OTEL_TENANT_HEADER"
ALWAYS = ["HERMES_OTEL_AUTH_HEADER", "OTEL_EXPORTER_OTLP_HEADERS", "HERMES_OTLP_HEADER_0", "HERMES_OTLP_HEADER_1"]
BLOCKED = [TRACE_TOKEN, HEALTH_TOKEN, TENANT, *ALWAYS]
# Look-alikes that are operator data, not a configured header source.
OPERATOR_VARS = ["BYO_COLLECTOR_URL", "OTEL_SERVICE_NAME", "HERMES_OTEL_MODE", "OTEL_EXPORTER_OTLP_ENDPOINT"]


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


# builder -> what a child built that way sees of ``names`` (``cwd``: the terminal's working directory).
_OBSERVE = {
    "terminal": lambda cwd, names: observe_terminal(local.LocalEnvironment(cwd=str(cwd), timeout=30), names),
    "background": lambda cwd, names: observe_child(local._make_run_env(dict(os.environ)), names),
    "subprocess": lambda cwd, names: observe_child(local._sanitize_subprocess_env(dict(os.environ)), names),
    # cron/scheduler_script.py's no-agent script env
    "cron_script": lambda cwd, names: observe_child(local.build_subprocess_env(strip_launch_profile=True), names),
    "inherit_credentials": lambda cwd, names: observe_child(local.hermes_subprocess_env(inherit_credentials=True), names),
}


@pytest.mark.parametrize("builder", ["terminal", "background", "subprocess", "cron_script", "inherit_credentials"])
def test_collector_header_vars_never_reach_children(isolated_home, monkeypatch, builder):
    _write_config(isolated_home / "hermes", monkeypatch)
    _set_all(monkeypatch)
    before = dict(os.environ)
    names = BLOCKED + OPERATOR_VARS
    observed = _OBSERVE[builder](isolated_home, names)
    assert observed == EXPECTED
    assert dict(os.environ) == before


def test_passthrough_cannot_re_allow_a_collector_header(isolated_home, monkeypatch):
    from terminal_backends.env_passthrough import register_env_passthrough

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
    assert _is_hermes_internal_secret("HERMES_OTEL_AUTH_HEADER")  # telemetry.otlp is still enabled


CONVENTIONAL = ["HERMES_OTEL_AUTH_HEADER", "OTEL_EXPORTER_OTLP_HEADERS"]
USER_OWN = "Authorization=Bearer%20user-own-app"


def _unconfigured(isolated_home, monkeypatch, body=""):
    home = isolated_home / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    if body:
        (home / "config.yaml").write_text(body, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in [n for n in os.environ if n.upper().startswith("HERMES_OTLP_HEADER_")]:
        monkeypatch.delenv(name)


_UNCONFIGURED_BODIES = {
    "no config": "",
    "both planes disabled": ("telemetry:\n  otlp:\n    enabled: false\n    endpoint: https://otel.example.com\n"
                             "monitoring:\n  export:\n    otlp:\n      enabled: false\n"),
}


@pytest.mark.parametrize("body", list(_UNCONFIGURED_BODIES))
def test_unconfigured_profile_strips_only_relays_adopted_names(isolated_home, monkeypatch, body):
    _unconfigured(isolated_home, monkeypatch, _UNCONFIGURED_BODIES[body])
    for name in CONVENTIONAL:
        assert not _is_hermes_internal_secret(name) and not _is_hermes_internal_secret(name.lower())
    assert _is_hermes_internal_secret("HERMES_OTLP_HEADER_0")  # Hermes' own name: never a child's
    assert not _is_hermes_internal_secret(TRACE_TOKEN)
    assert not _is_hermes_internal_secret("OTEL_EXPORTER_OTLP_ENDPOINT")


@pytest.mark.parametrize("builder", ["terminal", "background", "subprocess", "inherit_credentials"])
@pytest.mark.parametrize("body", list(_UNCONFIGURED_BODIES))
def test_unconfigured_profile_hands_the_users_own_otel_headers_through_unchanged(
        isolated_home, monkeypatch, builder, body):
    _unconfigured(isolated_home, monkeypatch, _UNCONFIGURED_BODIES[body])
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", USER_OWN)
    monkeypatch.setenv("HERMES_OTEL_AUTH_HEADER", SECRET)
    expected = {"OTEL_EXPORTER_OTLP_HEADERS": USER_OWN, "HERMES_OTEL_AUTH_HEADER": SECRET}
    observed = _OBSERVE[builder](isolated_home, CONVENTIONAL)
    assert observed == expected


@pytest.mark.parametrize("builder", ["terminal", "subprocess", "inherit_credentials"])
def test_relay_adopted_headers_strip_every_collector_name_even_unconfigured(isolated_home, monkeypatch, builder):
    _unconfigured(isolated_home, monkeypatch)
    for name in ALWAYS:  # HERMES_OTLP_HEADER_<n> present: Hermes adopted the standard headers
        monkeypatch.setenv(name, SECRET)
    observed = _OBSERVE[builder](isolated_home, ALWAYS)
    assert observed == dict.fromkeys(ALWAYS)


_CONFIGURED_BODIES = {
    "telemetry.otlp": "telemetry:\n  otlp:\n    enabled: true\n    endpoint: https://otel.example.com\n",
    "monitoring.export.otlp": "monitoring:\n  export:\n    otlp:\n      enabled: true\n      endpoint: https://c.example\n",
}


@pytest.mark.parametrize("plane", list(_CONFIGURED_BODIES))
def test_a_configured_plane_strips_the_standard_names_even_with_passthrough(isolated_home, monkeypatch, plane):
    from terminal_backends.env_passthrough import register_env_passthrough

    _unconfigured(isolated_home, monkeypatch, _CONFIGURED_BODIES[plane])
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", USER_OWN)
    monkeypatch.setenv("HERMES_OTEL_AUTH_HEADER", SECRET)
    register_env_passthrough(CONVENTIONAL)
    for env in (local._sanitize_subprocess_env(dict(os.environ)), local._make_run_env(dict(os.environ)),
                local.hermes_subprocess_env(inherit_credentials=True)):
        assert not set(CONVENTIONAL) & set(env)


def test_remote_backends_never_forward_the_standard_header_implicitly(isolated_home, monkeypatch):
    from terminal_backends.env_passthrough import register_env_passthrough
    from terminal_backends.remote_common import resolve_passthrough_env

    (isolated_home / "hermes").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(isolated_home / "hermes"))
    for name in [*ALWAYS, "OTEL_SERVICE_NAME"]:
        monkeypatch.setenv(name, SECRET)
    register_env_passthrough([*ALWAYS, "OTEL_SERVICE_NAME"])
    forwarded, _unset = resolve_passthrough_env(hermes_env_loader=dict)
    assert set(forwarded) == {"OTEL_SERVICE_NAME"}


def test_header_names_parser_reads_both_planes():
    from hermes_cli.config_secret_refs import otel_header_env_names

    cfg = {"telemetry": {"otlp": {"headers_env": {"Authorization": TRACE_TOKEN, "bad": 5}}},
           "monitoring": {"export": {"otlp": {"headers_env": {"x-api-key": f" {HEALTH_TOKEN} "}}}}}
    conventional = {"HERMES_OTEL_AUTH_HEADER", "OTEL_EXPORTER_OTLP_HEADERS"}
    assert otel_header_env_names(cfg) == {TRACE_TOKEN, HEALTH_TOKEN}  # written, but no plane enabled
    cfg["monitoring"]["export"]["otlp"]["enabled"] = True
    assert otel_header_env_names(cfg) == {TRACE_TOKEN, HEALTH_TOKEN, *conventional}
    assert otel_header_env_names(None) == frozenset()
    assert otel_header_env_names({"telemetry": {"otlp": {"enabled": "yes", "headers_env": ["x"]}}}) == conventional
    assert otel_header_env_names({"telemetry": {"otlp": {"enabled": "false"}}}) == frozenset()
