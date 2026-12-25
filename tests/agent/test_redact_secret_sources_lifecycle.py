"""Secret-source mask registration is per profile and follows revocation (#77165 review).

Split from test_redact_secret_sources.py: shape classification must not read another profile's
registered values, and a value a source no longer supplies stops being masked.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

from agent import redact_secret_sources
from agent.redact import redact_sensitive_text, register_vault_redaction_value
from agent.secret_sources import registry as reg_module
from agent.secret_sources.base import FetchResult
from agent.secret_sources.registry import AppliedVar, ApplyReport, SourceReport
from hermes_cli import env_loader
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

OPAQUE = "mxq7Tpl2vRw9Kd"
PATH = "/srv/workspace/project"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(redact_secret_sources, "_VALUES_BY_HOME", {})
    monkeypatch.setattr("agent.redact_vault_values._VAULT_REDACTION_VALUES", {})
    env_loader.reset_secret_source_cache()
    yield
    env_loader.reset_secret_source_cache()


@contextmanager
def _profile(home):
    token = set_hermes_home_override(str(home))
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def _home(tmp_path, name, config="secrets:\n  cmd:\n    enabled: true\n"):
    home = tmp_path / name
    home.mkdir()
    (home / "config.yaml").write_text(config, encoding="utf-8")
    return home


@pytest.mark.parametrize("registry", ["secret_source", "vault"])
def test_another_profiles_values_do_not_classify_this_profiles_config(tmp_path, registry):
    home_a, home_b = _home(tmp_path, "a"), _home(tmp_path, "b")
    with _profile(home_a):
        if registry == "vault":
            register_vault_redaction_value("workspace")
        else:
            redact_secret_sources.publish_secret_source_values(home_a, {"DB_PASSWORD": "workspace"})
        assert "workspace" not in redact_sensitive_text(PATH)  # A's registry is live while B publishes
        redact_secret_sources.publish_secret_source_values(home_b, {"PROJECT_DIR": PATH})
    with _profile(home_b):
        assert redact_secret_sources.redact_secret_source_values(PATH) == PATH


def _source(monkeypatch, pulls):
    """Each apply pass supplies the next dict from ``pulls``."""
    pulls = iter(pulls)

    def _apply_all(_cfg, _home, environ=None):
        secrets = next(pulls)
        environ.update(secrets)
        return ApplyReport(
            sources=[SourceReport(name="cmd", label="cmd", result=FetchResult(secrets=dict(secrets)),
                                  applied=list(secrets))],
            provenance={n: AppliedVar(name=n, source="cmd", shape="bulk", overrode_env=False) for n in secrets},
        )

    monkeypatch.setattr(reg_module, "apply_all", _apply_all)
    monkeypatch.setattr(reg_module, "enabled_source_names", lambda _cfg, _home: frozenset({"cmd"}))


@pytest.mark.parametrize("config", ["", "secrets:\n  command:\n    enabled: false\n"])
def test_failed_refresh_keeps_only_live_skipped_values_masked(tmp_path, monkeypatch, config):
    home = _home(tmp_path, "a", "secrets:\n  command:\n    enabled: true\n")
    other = "another4Opaque8Value"
    monkeypatch.setenv("VENDOR_TOKEN", OPAQUE)
    monkeypatch.setenv("OTHER_TOKEN", other)
    pulls = [FetchResult(secrets={"VENDOR_TOKEN": "unused", "OTHER_TOKEN": "unused"}),
             FetchResult(error="unavailable")]
    monkeypatch.setattr(reg_module, "_fetch_with_timeout", lambda *_: pulls.pop(0))
    env_loader._apply_external_secret_sources(home)
    assert env_loader.get_secret_source_values(home) == {"VENDOR_TOKEN": OPAQUE, "OTHER_TOKEN": other}
    with _profile(home):
        assert OPAQUE not in redact_sensitive_text(OPAQUE)
        assert other not in redact_sensitive_text(other)

    monkeypatch.setenv("OTHER_TOKEN", "replacement")
    env_loader.reset_secret_source_cache(home)
    env_loader._apply_external_secret_sources(home)
    assert not pulls
    assert env_loader.get_secret_source_values(home) == {}
    with _profile(home):
        assert OPAQUE not in redact_sensitive_text(OPAQUE)
        assert redact_sensitive_text(other) == other

    (home / "config.yaml").write_text(config, encoding="utf-8")
    env_loader.reset_secret_source_cache(home)
    env_loader._apply_external_secret_sources(home)
    assert os.environ["VENDOR_TOKEN"] == OPAQUE
    with _profile(home):
        assert redact_sensitive_text(OPAQUE) == OPAQUE


def test_overlapping_failed_refreshes_keep_a_skipped_value_masked(tmp_path, monkeypatch):
    home = _home(tmp_path, "a")
    home_key = env_loader.hermes_home_key(home)
    monkeypatch.setenv("VENDOR_TOKEN", OPAQUE)
    failed = [SourceReport(name="cmd", label="cmd", result=FetchResult(error="unavailable"))]
    a_took_record, b_at_publish, a_done = threading.Event(), threading.Event(), threading.Event()
    first = threading.get_ident()

    class _Record(dict):
        def pop(self, *args):
            value = super().pop(*args)
            if threading.get_ident() == first:
                a_took_record.set()
                b_at_publish.wait(2)  # a refresh B that runs in this window publishes before A resumes
            return value

    monkeypatch.setattr(env_loader, "_SKIPPED_SOURCE_VALUES_BY_HOME",
                        _Record({home_key: {("cmd", "VENDOR_TOKEN"): OPAQUE}}))
    publish = redact_secret_sources.publish_secret_source_values

    def _publish(*args, **kwargs):
        if threading.get_ident() != first:
            b_at_publish.set()
            a_done.wait(5)
        return publish(*args, **kwargs)

    monkeypatch.setattr(redact_secret_sources, "publish_secret_source_values", _publish)
    b = threading.Thread(target=lambda: (a_took_record.wait(5),
                                         env_loader._publish_live_source_values(home_key, home, {}, failed)))
    b.start()
    env_loader._publish_live_source_values(home_key, home, {}, failed)
    a_done.set()
    b.join(10)
    assert not b.is_alive(), "second refresh did not finish"

    with _profile(home):
        assert OPAQUE not in redact_sensitive_text(OPAQUE)


def test_value_the_source_stops_supplying_is_unmasked(tmp_path, monkeypatch):
    home = _home(tmp_path, "a")
    monkeypatch.delenv("VENDOR_TOKEN", raising=False)
    _source(monkeypatch, [{"VENDOR_TOKEN": OPAQUE}, {}])
    env_loader._apply_external_secret_sources(home)
    with _profile(home):
        assert OPAQUE not in redact_sensitive_text(f"x {OPAQUE}")

    env_loader.reset_secret_source_cache(home)
    env_loader._apply_external_secret_sources(home)

    with _profile(home):
        assert redact_secret_sources.redact_secret_source_values(f"x {OPAQUE}") == f"x {OPAQUE}"


@pytest.mark.parametrize("config", ["", "secrets:\n  cmd:\n    enabled: false\n"])
def test_removing_or_disabling_every_source_unmasks_its_values(tmp_path, monkeypatch, config):
    home = _home(tmp_path, "a")
    monkeypatch.delenv("VENDOR_TOKEN", raising=False)
    _source(monkeypatch, [{"VENDOR_TOKEN": OPAQUE}])
    env_loader._apply_external_secret_sources(home)

    (home / "config.yaml").write_text(config, encoding="utf-8")
    env_loader.reset_secret_source_cache(home)
    env_loader._apply_external_secret_sources(home)

    with _profile(home):
        assert redact_secret_sources.redact_secret_source_values(f"x {OPAQUE}") == f"x {OPAQUE}"



@pytest.mark.parametrize("config", ["", "secrets:\n  cmd:\n    enabled: false\n"])
def test_removed_routed_source_releases_mask(tmp_path, monkeypatch, config):
    # unsupportedpastels review on #155274: the routed no-config return must unregister too.
    home = _home(tmp_path, "routed")
    real_apply_all = reg_module.apply_all
    _source(monkeypatch, [{"VENDOR_TOKEN": OPAQUE}])
    assert env_loader.hydrate_profile_secret_sources(home) == {"VENDOR_TOKEN": OPAQUE}
    with _profile(home):
        assert OPAQUE not in redact_sensitive_text(f"bare {OPAQUE}")

    monkeypatch.setattr(reg_module, "apply_all", real_apply_all)  # the real registry skips a disabled source
    env_loader.reset_secret_source_cache(home)
    (home / "config.yaml").write_text(config, encoding="utf-8")
    assert env_loader.hydrate_profile_secret_sources(home) == {}

    with _profile(home):
        assert redact_sensitive_text(f"bare {OPAQUE}") == f"bare {OPAQUE}"


def test_startup_publish_leaves_the_redact_secrets_bridge_in_charge(tmp_path):
    # load_hermes_dotenv publishes source values BEFORE hermes_cli/main.py bridges security.redact_secrets
    # into HERMES_REDACT_SECRETS, and agent.redact snapshots that variable when it is first imported.
    key = "sk-proj-" + "abcdefghijklmnopqrstuvwx1234"
    script = "\n".join([
        "import os",
        "from agent.redact_secret_sources import publish_secret_source_values",
        f"publish_secret_source_values({str(tmp_path)!r}, {{'VENDOR_TOKEN': {OPAQUE!r}}})",
        "os.environ['HERMES_REDACT_SECRETS'] = 'false'  # the bridge",
        "from agent.redact import redact_sensitive_text",
        f"print(redact_sensitive_text('bare {OPAQUE} key {key}'))",
    ])
    env = {**os.environ, "HERMES_HOME": str(tmp_path), "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    env.pop("HERMES_REDACT_SECRETS", None)
    out = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True,
                         check=True, timeout=60).stdout
    assert OPAQUE not in out  # the source value stays masked whatever the preference
    assert key in out  # unrelated shapes follow the bridged redact_secrets: false
