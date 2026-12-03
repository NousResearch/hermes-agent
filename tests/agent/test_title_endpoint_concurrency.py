"""Shared-endpoint title admission contracts for #124563."""

import threading
from unittest.mock import MagicMock, patch

import pytest

import hermes_yaml as yaml
from agent import title_generator as tg


@pytest.fixture
def title_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def write(providers, title=None, main_provider=None):
        config = {"providers": providers, "auxiliary": {"title_generation": title or {}}}
        if main_provider:
            config["model"] = {"provider": main_provider}
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return path

    return write


def provider(base="http://localhost:8080/v1", value=None, **extra):
    row = {"base_url": base, **extra}
    if value is not None:
        row["capabilities"] = {"concurrent_requests": value}
    return row


@pytest.mark.parametrize("value,waits", [(True, False), (False, True), (None, True),
                                         ("true", True), (1, True), (0, True)])
def test_only_literal_endpoint_opt_in_starts_the_title_thread(title_config, value, waits):
    """An unstarted upgrade is retained for turn settlement; opt-in starts it now."""
    path = title_config({"worker": provider(value=value)})
    before = path.read_bytes()
    started = threading.Event()
    db = MagicMock()
    db.get_session_title.return_value = None
    with patch.object(tg, "auto_title_session", side_effect=lambda *a, **k: started.set()):
        upgrade = tg.maybe_auto_title(db, "capability-session", "Explain thread isolation", [],
                                     main_runtime={"provider": "custom:worker", "base_url": "http://localhost:8080/v1"})
        assert upgrade is not None
        try:
            assert (upgrade.ident is None) is waits
            if waits:
                tg.start_title_upgrade(upgrade)
            assert started.wait(10)
        finally:
            if upgrade.ident is not None:
                upgrade.join(10)
            tg._UPGRADE_THREADS.discard(upgrade)
    assert path.read_bytes() == before, "capability lookup must not migrate or save configuration"


@pytest.mark.parametrize("main_provider", ["custom:worker", "Custom:Worker", "local", "vllm", "lmstudio", "lm-studio"])
@pytest.mark.parametrize("title_provider", [None, "auto", "main", "custom:worker", "worker", "Worker Display"])
@pytest.mark.parametrize("capability", [True, False])
def test_provider_aliases_and_url_spelling_share_one_opt_in(title_config, main_provider, title_provider, capability):
    title_config({"worker": provider("HTTP://LOCALHOST:80/v1/", capability, name="Worker Display")},
                 {"provider": title_provider, "base_url": "http://localhost/v1"})
    assert tg.title_upgrade_must_wait_for_turn({"provider": main_provider, "base_url": "http://localhost:80/v1/"}) is not capability


@pytest.mark.parametrize("declaration,title,waits", [
    ("http://localhost:80/v1/", {}, False),
    ("http://localhost/V1", {}, True),
    ("http://localhost/v1?tenant=other", {}, True),
    ("http://elsewhere/v1", {}, True),
    ("https://localhost/v1", {}, True),
    ("http://localhost/v1", {"base_url": "http://localhost/V1"}, False),
])
def test_opt_in_is_scoped_to_the_full_endpoint(title_config, declaration, title, waits):
    title_config({"worker": provider(declaration, True)}, title)
    assert tg.title_upgrade_must_wait_for_turn({"provider": "custom", "base_url": "http://localhost/v1"}) is waits


@pytest.mark.parametrize("main_provider,main_url,declaration,waits", [
    ("vllm", "http://localhost:8080", "http://localhost:8080/v1", False),
    ("llama.cpp", "http://localhost:8080", "http://localhost:8080/v1", False),
    ("local", "http://localhost:8080", "http://localhost:8080/v1", True),
    ("lm-studio", "http://localhost:8080", "http://localhost:8080/v1", True),
    ("custom", "http://localhost:8080", "http://localhost:8080/v1", True),
    ("custom", "http://localhost:8080", "http://localhost:8080", False),
])
def test_local_root_urls_follow_the_auxiliary_router_only(title_config, main_provider, main_url, declaration, waits):
    title_config({"worker": provider(declaration, True)})
    assert tg.title_upgrade_must_wait_for_turn({"provider": main_provider, "base_url": main_url}) is waits


@pytest.mark.parametrize("reverse", [False, True])
def test_any_same_endpoint_false_vetoes_true_without_resolving_credentials(title_config, reverse):
    rows = {"allow": provider(value=True, key_cmd="must-not-run"),
            "deny": provider("HTTP://LOCALHOST:8080/v1/", False)}
    title_config(dict(reversed(list(rows.items()))) if reverse else rows)
    assert tg.title_upgrade_must_wait_for_turn({"provider": "custom:allow", "base_url": "http://localhost:8080/v1"})


@pytest.mark.parametrize("title", [{}, {"model": "single-slot-model"}])
def test_a_same_endpoint_model_false_cannot_be_overridden(title_config, title):
    title_config({"worker": provider(value=True, models={"single-slot-model": {"concurrent_requests": False}})}, title)
    assert tg.title_upgrade_must_wait_for_turn({"provider": "custom:worker", "model": "single-slot-model",
                                              "base_url": "http://localhost:8080/v1"})


def test_other_endpoint_false_does_not_veto_and_model_true_does_not_authorize(title_config):
    title_config({"worker": provider(value=True), "other": provider("http://elsewhere/v1", False)})
    runtime = {"provider": "custom:worker", "base_url": "http://localhost:8080/v1"}
    assert not tg.title_upgrade_must_wait_for_turn(runtime)
    title_config({"worker": provider(models={"model": {"concurrent_requests": True}})})
    assert tg.title_upgrade_must_wait_for_turn(runtime)


@pytest.mark.parametrize("error", [OSError("read failed"), ValueError("invalid configuration")])
def test_config_failure_keeps_the_title_deferred(error):
    with patch("hermes_cli.config.load_config_readonly", side_effect=error):
        assert tg.title_upgrade_must_wait_for_turn({"provider": "custom", "base_url": "http://localhost/v1"})


def test_unavailable_config_backend_keeps_the_title_deferred():
    from hermes_cli.config_backend import ConfigBackendUnavailable

    with patch("hermes_cli.config.load_config_readonly", side_effect=ConfigBackendUnavailable("not-installed")):
        assert tg.title_upgrade_must_wait_for_turn({"provider": "custom", "base_url": "http://localhost/v1"})


@pytest.mark.parametrize("legacy_allows", [True, False])
def test_duplicate_names_across_config_formats_cannot_hide_a_false(tmp_path, monkeypatch, legacy_allows):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = {"custom_providers": [provider(value=legacy_allows, name="worker")],
              "providers": {"worker": provider(value=not legacy_allows)}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    assert tg.title_upgrade_must_wait_for_turn({"provider": "custom:worker", "base_url": "http://localhost:8080/v1"})


@pytest.mark.parametrize("base", ["not-a-url", "http://localhost:bad/v1", "http://[", "http://local host/v1"])
def test_malformed_endpoint_opt_in_does_not_escape_the_guard(title_config, base):
    title_config({"worker": provider(base, True)})
    assert tg.title_upgrade_must_wait_for_turn({"provider": "custom:worker", "base_url": base})


@pytest.mark.parametrize("title_provider", [None, "auto"])
@pytest.mark.parametrize("capability", [None, False])
def test_unused_auto_url_cannot_bypass_the_main_endpoint_guard(title_config, title_provider, capability):
    title_config({"worker": provider(value=capability)},
                 {"provider": title_provider, "base_url": "http://elsewhere/v1"})
    assert tg.title_upgrade_must_wait_for_turn({
        "provider": "custom:worker", "base_url": "http://localhost:8080/v1"
    })


def test_failed_config_read_cannot_reuse_a_last_known_good_opt_in(title_config):
    from hermes_cli.config import load_config_readonly
    from hermes_cli.config_read_errors import FailedConfigRead

    path = title_config({"worker": provider(value=True)})
    runtime = {"provider": "custom:worker", "base_url": "http://localhost:8080/v1"}
    assert not tg.title_upgrade_must_wait_for_turn(runtime)
    path.write_text("providers: [broken YAML", encoding="utf-8")
    fallback = load_config_readonly()
    assert isinstance(fallback, FailedConfigRead)
    assert fallback["providers"]["worker"]["capabilities"]["concurrent_requests"] is True
    assert tg.title_upgrade_must_wait_for_turn(runtime)
    assert path.read_bytes() == b"providers: [broken YAML"
    title_config({"worker": provider(value=True)})
    assert not tg.title_upgrade_must_wait_for_turn(runtime), "a repaired config can opt in again"


@pytest.mark.parametrize("title", [
    {"provider": "main", "base_url": "http://elsewhere/v1"},
    {"provider": "custom:worker", "base_url": "http://elsewhere/v1"},
    {"base_url": "http://elsewhere/v1", "api_key": "synthetic-test-key"},
    {"provider": "auto", "base_url": "http://elsewhere/v1", "api_key": "synthetic-test-key"},
])
def test_effective_url_override_keeps_independent_endpoint_concurrency(title_config, title):
    title_config({"worker": provider(value=False)}, title, main_provider="custom:worker")
    assert not tg.title_upgrade_must_wait_for_turn({
        "provider": "custom:worker", "base_url": "http://localhost:8080/v1"
    })


@pytest.mark.parametrize("title_provider", ["custom:titles", "titles", "Titles Display"])
@pytest.mark.parametrize("base", ["http://elsewhere/v1", "http://localhost:8080/v1"])
def test_named_title_route_uses_the_configured_endpoint(title_config, title_provider, base):
    title_config({"worker": provider(value=False), "titles": provider(base, name="Titles Display")},
                 {"provider": title_provider})
    assert tg.title_upgrade_must_wait_for_turn({
        "provider": "custom:worker", "base_url": "http://localhost:8080/v1"
    }) is (base == "http://localhost:8080/v1")


@pytest.mark.parametrize("key_field", ["key_env", "api_key_env"])
def test_unresolved_auxiliary_key_keeps_url_admission_conservative(title_config, key_field):
    title_config({"worker": provider(value=True)},
                 {"base_url": "http://elsewhere/v1", key_field: "TITLE_TEST_SECRET"})
    assert tg.title_upgrade_must_wait_for_turn({
        "provider": "custom:worker", "base_url": "http://localhost:8080/v1"
    })


def test_named_route_lookup_reads_neither_secrets_nor_key_commands(title_config):
    title_config({"worker": provider(value=True, key_env="TITLE_TEST_SECRET", key_cmd="must-not-run")},
                 {"provider": "custom:worker"})
    with patch("hermes_cli.runtime_provider_custom.get_secret_str") as secret, \
            patch("subprocess.run") as run, patch("subprocess.Popen") as popen:
        assert not tg.title_upgrade_must_wait_for_turn({
            "provider": "custom:worker", "base_url": "http://localhost:8080/v1"
        })
        secret.assert_not_called()
        run.assert_not_called()
        popen.assert_not_called()


@pytest.mark.parametrize("title", [{"provider": "custom", "base_url": "http://elsewhere/v1"}, {"provider": "openrouter"}])
def test_independent_title_routes_keep_existing_concurrency(title_config, title):
    title_config({"worker": provider(value=False)}, title)
    assert not tg.title_upgrade_must_wait_for_turn({"provider": "custom:worker", "base_url": "http://localhost:8080/v1"})


@pytest.mark.parametrize("title_provider", ["auto", "main"])
@pytest.mark.parametrize("capability", [True, False])
def test_inherited_pin_uses_the_main_local_alias_route(title_config, title_provider, capability):
    title_config({"worker": provider(value=capability)},
                 {"provider": title_provider, "base_url": "http://localhost:8080/v1"}, main_provider="vllm")
    assert tg.title_upgrade_must_wait_for_turn({
        "provider": "vllm", "base_url": "http://localhost:8080"
    }) is not capability


@pytest.mark.parametrize("base", ["not-a-url", "http://localhost:bad/v1", "http://[", "http://local host/v1"])
def test_invalid_explicit_title_url_does_not_use_an_endpoint_opt_in(title_config, base):
    title_config({"worker": provider(value=True)}, {"provider": "custom", "base_url": base})
    assert tg.title_upgrade_must_wait_for_turn({
        "provider": "custom:worker", "base_url": "http://localhost:8080/v1"
    })


@pytest.mark.parametrize("suffix", ["?tenant=one", "?", "#route"])
def test_local_root_with_query_or_fragment_is_not_assumed_to_be_v1(title_config, suffix):
    title_config({"worker": provider(value=True)})
    assert tg.title_upgrade_must_wait_for_turn({
        "provider": "vllm", "base_url": "http://localhost:8080" + suffix
    })


def test_query_value_trailing_slash_cannot_be_folded_into_an_opt_in(title_config):
    title_config({"worker": provider("http://localhost:8080/v1?tenant=one/", True)})
    assert tg.title_upgrade_must_wait_for_turn({
        "provider": "custom:worker", "base_url": "http://localhost:8080/v1?tenant=one"
    })
