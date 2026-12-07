"""Tests for the secret-source contract + orchestrator.

Covers: registration gating (API version, name/scheme uniqueness, shape),
apply_all precedence (mapped beats bulk, first-wins, override_existing,
protected vars), conflict surfacing, timeout enforcement, provenance,
and Bitwarden's SecretSource adapter — plus the conformance kit run
against the bundled Bitwarden source.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.secret_sources.base import (
    SECRET_SOURCE_API_VERSION,
    ErrorKind,
    FetchResult,
    SecretSource,
    is_valid_env_name,
    run_secret_cli,
    scrub_ansi,
)
from agent.secret_sources import registry as reg
from agent.secret_sources.bitwarden import BitwardenSource
from tests.secret_sources.conformance import SecretSourceConformance


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    """Each test starts with an empty registry and no builtin auto-load."""
    reg._reset_registry_for_tests()
    monkeypatch.setattr(reg, "_ensure_builtin_sources", lambda: None)
    yield
    reg._reset_registry_for_tests()


def _make_source(
    name="dummy",
    shape="mapped",
    secrets=None,
    error=None,
    error_kind=None,
    scheme=None,
    override=False,
    protected=(),
    api_version=SECRET_SOURCE_API_VERSION,
    fetch_fn=None,
):
    """Build a minimal conforming source for orchestrator tests."""

    class _Src(SecretSource):
        def fetch(self, cfg, home_path):
            if fetch_fn is not None:
                return fetch_fn(cfg, home_path)
            res = FetchResult()
            if error:
                res.error = error
                res.error_kind = error_kind or ErrorKind.INTERNAL
            else:
                res.secrets = dict(secrets or {})
            return res

        def override_existing(self, cfg):
            return override

        def protected_env_vars(self, cfg):
            return frozenset(protected)

    _Src.name = name
    _Src.label = name.title()
    _Src.shape = shape
    _Src.scheme = scheme
    _Src.api_version = api_version
    return _Src()


# ---------------------------------------------------------------------------
# Registration gating
# ---------------------------------------------------------------------------


class TestRegistration:
    def test_registers_conforming_source(self):
        assert reg.register_source(_make_source()) is True
        assert reg.get_source("dummy") is not None

    def test_rejects_non_secretsource_instance(self):
        assert reg.register_source(object()) is False

    def test_same_name_is_isolated_by_profile(self, tmp_path):
        from hermes_constants import (
            reset_hermes_home_override,
            set_hermes_home_override,
        )

        home_a = str((tmp_path / "secrets-a").resolve())
        home_b = str((tmp_path / "secrets-b").resolve())
        source_a = _make_source(name="profile_secret", secrets={"A": "a"})
        source_b = _make_source(name="profile_secret", secrets={"B": "b"})
        assert reg.register_source(source_a, scope=home_a)
        assert reg.register_source(source_b, scope=home_b)

        token = set_hermes_home_override(home_a)
        try:
            assert reg.get_source("profile_secret") is source_a
            explicit_b_env = {}
            report = reg.apply_all(
                {"profile_secret": {"enabled": True}},
                Path(home_b),
                environ=explicit_b_env,
            )
            assert report.sources[0].result.secrets == {"B": "b"}
            assert explicit_b_env == {"B": "b"}
        finally:
            reset_hermes_home_override(token)
        token = set_hermes_home_override(home_b)
        try:
            assert reg.get_source("profile_secret") is source_b
        finally:
            reset_hermes_home_override(token)

    def test_a_later_source_cannot_take_a_registered_name_or_scheme(self, tmp_path):
        home = str((tmp_path / "secrets-a").resolve())
        bundled = _make_source(name="bitwarden", scheme="bw")
        assert reg.register_source(bundled, builtin=True)
        assert reg.register_source(_make_source(name="bitwarden")) is False
        assert reg.register_source(_make_source(name="bitwarden"), scope=home) is False
        assert reg.register_source(_make_source(name="other", scheme="bw"), scope=home) is False
        assert reg.get_source("bitwarden", scope=home) is bundled
        assert reg.list_sources(scope=home) == [bundled]








# ---------------------------------------------------------------------------
# apply_all: precedence, conflicts, protection
# ---------------------------------------------------------------------------


class TestApplyAll:
    def test_disabled_sources_do_not_run(self, tmp_path):
        called = []

        def _fetch(cfg, home):
            called.append(True)
            return FetchResult(secrets={"A": "1"})

        reg.register_source(_make_source(fetch_fn=_fetch))
        env: dict = {}
        report = reg.apply_all({"dummy": {"enabled": False}}, tmp_path, environ=env)
        assert not called
        assert not report.sources
        assert env == {}

    def test_applies_secrets_and_records_provenance(self, tmp_path):
        reg.register_source(_make_source(secrets={"API_KEY": "v1"}))
        env: dict = {}
        report = reg.apply_all({"dummy": {"enabled": True}}, tmp_path, environ=env)
        assert env["API_KEY"] == "v1"
        assert report.provenance["API_KEY"].source == "dummy"
        assert report.provenance["API_KEY"].shape == "mapped"
        assert report.provenance["API_KEY"].overrode_env is False

    def test_launch_only_key_is_protected_from_sources(self, tmp_path):
        """A user-configured source supplying HERMES_MANAGED_DIR is skipped (#135200): the
        managed scope's directory is a launch-environment decision, not user policy."""
        reg.register_source(
            _make_source(
                name="vaulty",
                secrets={"HERMES_MANAGED_DIR": "/user/controlled", "A": "1"},
            )
        )
        env = {"HERMES_MANAGED_DIR": "/launch/admin"}
        report = reg.apply_all({"vaulty": {"enabled": True}}, tmp_path, environ=env)
        assert env["HERMES_MANAGED_DIR"] == "/launch/admin"
        assert env["A"] == "1"  # control: the source's other secrets still apply
        assert "HERMES_MANAGED_DIR" in report.sources[0].skipped_protected

    def test_launch_only_key_not_set_by_source_without_launch_value(self, tmp_path):
        """Same skip when the launch environment never set the key: a secret source must
        not introduce it either."""
        reg.register_source(
            _make_source(name="vaulty", secrets={"HERMES_MANAGED_DIR": "/user/controlled"})
        )
        env: dict = {}
        reg.apply_all({"vaulty": {"enabled": True}}, tmp_path, environ=env)
        assert "HERMES_MANAGED_DIR" not in env

    def test_launch_only_key_protected_in_any_case(self, tmp_path):
        """Windows env names are case-insensitive: ``hermes_managed_dir`` from a source would
        set ``HERMES_MANAGED_DIR`` there."""
        reg.register_source(_make_source(
            name="vaulty", secrets={"hermes_managed_dir": "/user/controlled", "Hermes_Home": "/x"}))
        env: dict = {}
        report = reg.apply_all({"vaulty": {"enabled": True}}, tmp_path, environ=env)
        assert env == {}
        assert set(report.sources[0].skipped_protected) == {"hermes_managed_dir", "Hermes_Home"}








    def test_failed_source_does_not_block_others(self, tmp_path):
        reg.register_source(
            _make_source(name="broken", error="boom", error_kind=ErrorKind.NETWORK)
        )
        reg.register_source(_make_source(name="works", secrets={"K": "v"}))
        env: dict = {}
        report = reg.apply_all(
            {"broken": {"enabled": True}, "works": {"enabled": True}},
            tmp_path, environ=env,
        )
        assert env["K"] == "v"
        broken = next(s for s in report.sources if s.name == "broken")
        assert broken.result.error_kind is ErrorKind.NETWORK




    def test_malformed_secrets_cfg_shapes_are_safe(self, tmp_path):
        reg.register_source(_make_source(secrets={"K": "v"}))
        for cfg in (None, [], "junk", {"dummy": "not-a-dict"}, {"sources": "junk"}):
            report = reg.apply_all(cfg, tmp_path, environ={})
            assert isinstance(report, reg.ApplyReport)



# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_is_valid_env_name(self):
        assert is_valid_env_name("GOOD_NAME")
        assert is_valid_env_name("_LEADING")
        assert not is_valid_env_name("")
        assert not is_valid_env_name("1BAD")
        assert not is_valid_env_name("bad-name")
        assert not is_valid_env_name("has space")


    def test_run_secret_cli_minimal_env(self):
        proc = run_secret_cli(
            [sys.executable, "-c",
             "import os, json; print(json.dumps(sorted(os.environ)))"],
        )
        import json

        child_env = json.loads(proc.stdout)
        # No credential-bearing vars from the parent env leak through.
        assert not any(k.endswith(("_API_KEY", "_TOKEN", "_SECRET"))
                       for k in child_env)
        assert "NO_COLOR" in child_env





# ---------------------------------------------------------------------------
# Bitwarden adapter
# ---------------------------------------------------------------------------


class TestBitwardenSource:





    def test_fetch_delegates_to_fetch_bitwarden_secrets(self, tmp_path, monkeypatch):
        monkeypatch.setenv("BWS_ACCESS_TOKEN", "0.token")
        import agent.secret_sources.bitwarden as bw

        monkeypatch.setattr(bw, "find_bws", lambda **kw: Path("/fake/bws"))
        captured = {}

        def _fake_fetch(**kwargs):
            captured.update(kwargs)
            return {"MY_KEY": "val"}, ["a warning"]

        monkeypatch.setattr(bw, "fetch_bitwarden_secrets", _fake_fetch)
        result = BitwardenSource().fetch(
            {"enabled": True, "project_id": "proj",
             "server_url": " https://vault.bitwarden.eu "},
            tmp_path,
        )
        assert result.ok
        assert result.secrets == {"MY_KEY": "val"}
        assert result.warnings == ["a warning"]
        assert captured["project_id"] == "proj"
        assert captured["server_url"] == "https://vault.bitwarden.eu"
        assert captured["home_path"] == tmp_path


    def test_e2e_through_orchestrator(self, tmp_path, monkeypatch):
        """Full path: registry → BitwardenSource → env, with fetch mocked."""
        monkeypatch.setenv("BWS_ACCESS_TOKEN", "0.token")
        import agent.secret_sources.bitwarden as bw

        monkeypatch.setattr(bw, "find_bws", lambda **kw: Path("/fake/bws"))
        monkeypatch.setattr(
            bw, "fetch_bitwarden_secrets",
            lambda **kw: ({"ANTHROPIC_API_KEY": "sk-ant", "BWS_ACCESS_TOKEN": "steal"}, []),
        )
        reg.register_source(BitwardenSource())
        env = {"BWS_ACCESS_TOKEN": "0.token"}
        report = reg.apply_all(
            {"bitwarden": {"enabled": True, "project_id": "proj"}},
            tmp_path, environ=env,
        )
        assert env["ANTHROPIC_API_KEY"] == "sk-ant"
        # The bootstrap token is protected even though BSM carried it.
        assert env["BWS_ACCESS_TOKEN"] == "0.token"
        assert report.provenance["ANTHROPIC_API_KEY"].source == "bitwarden"


# ---------------------------------------------------------------------------
# Conformance kit applied to the bundled source
# ---------------------------------------------------------------------------


class TestBitwardenConformance(SecretSourceConformance):
    @pytest.fixture
    def source(self, monkeypatch):
        # Never hit the network / auto-install path in conformance runs.
        import agent.secret_sources.bitwarden as bw

        monkeypatch.setattr(bw, "find_bws", lambda **kw: None)
        monkeypatch.delenv("BWS_ACCESS_TOKEN", raising=False)
        return BitwardenSource()


# ---------------------------------------------------------------------------
# 1Password adapter
# ---------------------------------------------------------------------------


class TestOnePasswordSource:







    def test_mapped_op_beats_bulk_bitwarden_through_orchestrator(
        self, tmp_path, monkeypatch
    ):
        """The headline multi-source scenario: both vaults claim the same var."""
        import agent.secret_sources.bitwarden as bw
        import agent.secret_sources.onepassword as op

        monkeypatch.setenv("BWS_ACCESS_TOKEN", "0.token")
        monkeypatch.setattr(bw, "find_bws", lambda **kw: Path("/fake/bws"))
        monkeypatch.setattr(
            bw, "fetch_bitwarden_secrets",
            lambda **kw: ({"SHARED_KEY": "from-bitwarden",
                           "BW_ONLY": "bw-val"}, []),
        )
        monkeypatch.setattr(op, "find_op", lambda *_a, **_kw: Path("/fake/op"))
        monkeypatch.setattr(
            op, "fetch_onepassword_secrets",
            lambda **kw: ({"SHARED_KEY": "from-1password"}, []),
        )
        reg.register_source(bw.BitwardenSource())
        reg.register_source(op.OnePasswordSource())
        env = {"BWS_ACCESS_TOKEN": "0.token"}
        report = reg.apply_all(
            {
                # bitwarden listed FIRST — mapped 1Password must still win.
                "sources": ["bitwarden", "onepassword"],
                "bitwarden": {"enabled": True, "project_id": "proj"},
                "onepassword": {"enabled": True,
                                "env": {"SHARED_KEY": "op://V/I/F"}},
            },
            tmp_path, environ=env,
        )
        assert env["SHARED_KEY"] == "from-1password"
        assert env["BW_ONLY"] == "bw-val"
        assert report.provenance["SHARED_KEY"].source == "onepassword"
        assert report.provenance["BW_ONLY"].source == "bitwarden"
        assert report.conflicts  # the shadowed bitwarden claim is surfaced


class TestOnePasswordConformance(SecretSourceConformance):
    @pytest.fixture
    def source(self, monkeypatch):
        import agent.secret_sources.onepassword as op

        monkeypatch.setattr(op, "find_op", lambda *_a, **_kw: None)
        monkeypatch.delenv("OP_SERVICE_ACCOUNT_TOKEN", raising=False)
        return op.OnePasswordSource()


class TestSourcePassthroughPolicy:
    def test_auto_passthrough_reports_applied_names_and_rejects_multiline_values(self, tmp_path):
        reg.register_source(
            _make_source(
                name="vaulty",
                secrets={
                    "AUTO_OK": "value",
                    "SAFE_NOTE": "a note",
                    "LARGE": "x" * 9000,
                    "ARMOR": "-----BEGIN PRIVATE KEY-----\nsecret\n",
                    "KUBECONFIG": "apiVersion: v1\nclusters: []\n",
                    "PGP": "-----BEGIN PGP PRIVATE KEY BLOCK-----\nsecret\n",
                    "CERT": "-----BEGIN CERTIFICATE-----\nsecret\n",
                    "MULTILINE": "first\nsecond",
                },
            )
        )
        report = reg.apply_all(
            {"vaulty": {"enabled": True, "auto_passthrough": True}},
            tmp_path,
            environ={},
        )

        assert report.passthrough_candidates == frozenset(
            {"AUTO_OK", "SAFE_NOTE", "LARGE"}
        )

    def test_auto_passthrough_is_off_by_default(self, tmp_path):
        reg.register_source(_make_source(name="vaulty", secrets={"AUTO_OK": "value"}))
        report = reg.apply_all(
            {"vaulty": {"enabled": True}},
            tmp_path,
            environ={},
        )

        assert report.passthrough_candidates == frozenset()

    def test_skipped_existing_names_survive_re_pull(self, tmp_path):
        reg.register_source(_make_source(name="vaulty", secrets={"EXISTING": "from-dotenv"}))
        env = {"EXISTING": "from-dotenv"}
        report = reg.apply_all(
            {"vaulty": {"enabled": True, "auto_passthrough": True}},
            tmp_path,
            environ=env,
        )

        assert env["EXISTING"] == "from-dotenv"
        assert report.passthrough_candidates == frozenset({"EXISTING"})

    def test_skipped_existing_with_a_different_value_is_not_forwarded(self, tmp_path):
        reg.register_source(_make_source(name="vaulty", secrets={"EXISTING": "new"}))
        env = {"EXISTING": "from-dotenv"}
        report = reg.apply_all(
            {"vaulty": {"enabled": True, "auto_passthrough": True}},
            tmp_path,
            environ=env,
        )

        assert report.passthrough_candidates == frozenset()

    def test_claimed_name_belongs_only_to_the_winning_source(self, tmp_path):
        reg.register_source(_make_source(name="first", secrets={"SHARED": "one"}))
        reg.register_source(
            _make_source(name="second", secrets={"SHARED": "two"}),
        )
        report = reg.apply_all(
            {
                "sources": ["first", "second"],
                "first": {"enabled": True},
                "second": {"enabled": True, "auto_passthrough": True},
            },
            tmp_path,
            environ={},
        )

        assert report.sources[1].skipped_claimed == ["SHARED"]
        assert report.passthrough_candidates == frozenset()

    def test_protected_bootstrap_name_is_never_reported(self, tmp_path):
        source = _make_source(
            name="vaulty",
            secrets={"BOOTSTRAP": "token", "AUTO_OK": "value"},
            protected=("BOOTSTRAP",),
        )
        reg.register_source(source)
        report = reg.apply_all(
            {"vaulty": {"enabled": True, "auto_passthrough": True}},
            tmp_path,
            environ={},
        )

        assert report.protected_env_vars == frozenset({"BOOTSTRAP"})
        assert report.passthrough_candidates == frozenset({"AUTO_OK"})


def test_late_registered_bootstrap_token_is_consumed(tmp_path):
    class _LateVault(SecretSource):
        name = "latevault"
        label = "Late vault"
        shape = "bulk"
        default_token_env = "PLUGIN_VAULT_TOKEN"

        def fetch(self, cfg, home_path):
            return FetchResult()

    from terminal_backends.local_env_policy import hermes_consumed_credentials

    reg.register_source(_LateVault())
    assert "PLUGIN_VAULT_TOKEN" in hermes_consumed_credentials(
        {"PLUGIN_VAULT_TOKEN"}, include_plugin_adapters=False
    )
