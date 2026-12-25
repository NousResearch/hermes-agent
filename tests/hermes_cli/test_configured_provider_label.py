"""A configured endpoint is named by its own ``name:`` wherever Hermes names a provider to a person.

Every ``providers:`` / ``custom_providers:`` entry runs on the internal ``custom`` adapter, and
``provider_label`` / ``get_label`` looked that id up in the built-in catalog, so a failed turn on an
endpoint the user named "Team Gateway" read "custom rejected this request" and the error card and
billing copy said "custom" / "Custom". Exercised through a real ``config.yaml`` in the suite's temp
``HERMES_HOME``.
"""

from types import SimpleNamespace

import pytest

_CONFIG = """\
model:
  provider: custom:gw
  default: m1
providers:
  gw:
    name: Team Gateway
    base_url: https://gw.example/v1
    api_key: sk-test
  plain:
    base_url: https://plain.example/v1
custom_providers:
  - name: Legacy Box
    base_url: http://10.0.0.5:8000/v1
"""


@pytest.fixture
def named_endpoints():
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(_CONFIG, encoding="utf-8")


@pytest.mark.parametrize("provider", ["custom", "gw", "custom:gw", "GW"])
def test_every_id_of_a_named_endpoint_reads_its_name(named_endpoints, provider):
    from hermes_cli.models import provider_label
    from hermes_cli.providers import get_label

    assert provider_label(provider) == "Team Gateway"
    assert get_label(provider) == "Team Gateway"


def test_failure_copy_error_card_and_billing_name_the_endpoint(named_endpoints):
    from agent.billing_links import build_billing_block
    from agent.error_classifier import FailoverReason
    from agent.error_surface import build_error_surface_from_result
    from agent.turn_failure_copy import nonretryable_copy

    classified = SimpleNamespace(reason=FailoverReason.format_error, is_auth=False, error_context=None, message="")
    copy = nonretryable_copy(classified, provider="custom", model="m1", summary="bad")
    surface = build_error_surface_from_result(
        {"failed": True, "failure_reason": "format_error", "error": "bad"}, provider="custom", model="m1")
    billing = build_billing_block(provider="custom", base_url="https://gw.example/v1", model="m1")

    assert copy.startswith("Team Gateway rejected")
    assert surface["provider_label"] == "Team Gateway"
    assert billing.provider_label == "Team Gateway"


def test_bare_custom_follows_the_live_turns_endpoint(named_endpoints):
    """The runtime reports ``custom`` for every entry: the label is the one the turn is actually on."""
    from agent.auxiliary_client import reset_runtime_main, set_runtime_main
    from hermes_cli.models import provider_label

    token = set_runtime_main("custom", "m", requested_provider="custom:legacy-box", base_url="http://10.0.0.5:8000/v1")
    try:
        assert provider_label("custom") == "Legacy Box"
    finally:
        reset_runtime_main(token)


def test_builtins_unnamed_entries_and_plain_custom_keep_their_labels(named_endpoints):
    from hermes_cli.models import provider_label

    assert provider_label("openrouter") == "OpenRouter"
    assert provider_label("anthropic") == "Anthropic"
    assert provider_label("auto") == "Auto"
    assert provider_label("plain") == "plain"


def test_bare_custom_without_a_named_endpoint_is_unchanged():
    from hermes_cli.models import provider_label
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(
        "model:\n  provider: custom\n  default: m\n  base_url: http://localhost:8080/v1\n", encoding="utf-8")
    assert provider_label("custom") == "custom"


def test_an_entry_keyed_by_a_builtin_name_reads_its_name():
    """``providers.anthropic`` with its own ``base_url`` routes ``anthropic`` to the user's endpoint
    (runtime ``provider=custom, requested_provider=anthropic``): the copy names that endpoint."""
    from agent.auxiliary_client import reset_runtime_main, set_runtime_main
    from agent.billing_links import build_billing_block
    from hermes_cli.models import provider_label
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(
        "model:\n  provider: anthropic\n  default: m\nproviders:\n  anthropic:\n    name: My Anthropic Proxy\n"
        "    base_url: https://proxy.example/v1\n    api_key: sk-test\n", encoding="utf-8")
    token = set_runtime_main("custom", "m", requested_provider="anthropic", base_url="https://proxy.example/v1")
    try:
        assert provider_label("custom") == "My Anthropic Proxy"
        assert provider_label("anthropic") == "My Anthropic Proxy"
        billing = build_billing_block(provider="custom", base_url="https://proxy.example/v1", model="m")
        assert billing.provider_label == "My Anthropic Proxy"
    finally:
        reset_runtime_main(token)


def test_a_builtin_settings_block_without_an_endpoint_keeps_the_builtin_label():
    from hermes_cli.models import provider_label
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(
        "providers:\n  anthropic:\n    name: Not An Endpoint\n", encoding="utf-8")
    assert provider_label("anthropic") == "Anthropic"


def test_a_custom_fallback_is_named_by_its_own_endpoint_never_the_primarys(named_endpoints):
    """The runtime is bound once per turn to the primary; a ``provider: custom`` fallback that fails
    is named from its own ``base_url``: its entry's name, else plain ``custom``."""
    from agent.auxiliary_client import reset_runtime_main, set_runtime_main
    from agent.billing_links import build_billing_block
    from agent.error_classifier import FailoverReason
    from agent.error_surface import build_error_surface_from_result
    from agent.turn_failure_copy import nonretryable_copy
    from hermes_constants import get_hermes_home

    config = get_hermes_home() / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace(
        "  plain:\n", "  gw2:\n    name: Second Gateway\n    base_url: https://gw2.example/v1\n  plain:\n"),
        encoding="utf-8")
    classified = SimpleNamespace(reason=FailoverReason.format_error, is_auth=False, error_context=None, message="")
    failed = {"failed": True, "failure_reason": "format_error", "error": "bad"}
    token = set_runtime_main("custom", "m1", requested_provider="custom:gw", base_url="https://gw.example/v1")
    try:
        for url, label in (("https://gw2.example/v1", "Second Gateway"), ("http://localhost:8000/v1", None)):
            agent = SimpleNamespace(provider="custom", base_url=url)
            copy = nonretryable_copy(classified, provider="custom", model="m", summary="bad", agent=agent)
            assert copy.startswith(f"{label or 'custom'} rejected")
            assert build_billing_block(provider="custom", base_url=url, model="m").provider_label == (label or "Custom")
            surface = build_error_surface_from_result(failed, provider="custom", model="m", base_url=url)
            assert surface["provider_label"] == (label or "custom")
        # The primary's own route still reads the primary's name.
        assert build_billing_block(provider="custom", base_url="https://gw.example/v1/", model="m").provider_label \
            == "Team Gateway"
    finally:
        reset_runtime_main(token)
