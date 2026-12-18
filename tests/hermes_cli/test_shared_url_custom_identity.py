"""Two ``providers:`` entries on one relay URL, each with its own key and model (#143568).

A bare ``custom`` session row keeps only the URL and the model. Every resume heal (TUI resume,
workdir restore, CLI /model, gateway session config) recovers its identity through
``canonical_custom_identity``, which must name the entry serving that model, not the first entry on
the URL: resuming onto the first one bills its key for a model it never declared.
"""

import json

from hermes_cli.runtime_provider import canonical_custom_identity, resolve_runtime_provider

RELAY = "https://relay.example.test/v1"
CONFIG = {
    "model": {"provider": "custom:77-api", "default": "glm-5.3"},
    "providers": {
        "77-api": {"api": RELAY, "key_env": "HERMES_TEST_RELAY_GLM_KEY", "discover_models": False,
                   "models": {"glm-5.3": {}}},
        "77-api-deepseek": {"api": RELAY, "key_env": "HERMES_TEST_RELAY_DS_KEY", "discover_models": False,
                            "models": {"DeepSeek-V4.1-Flash": {}}},
    },
}


def test_bare_custom_row_on_a_shared_url_resumes_on_the_entry_serving_its_model(monkeypatch):
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(json.dumps(CONFIG))
    monkeypatch.setenv("HERMES_TEST_RELAY_GLM_KEY", "glm-key")
    monkeypatch.setenv("HERMES_TEST_RELAY_DS_KEY", "ds-key")

    for model, entry, key in (("DeepSeek-V4.1-Flash", "custom:77-api-deepseek", "ds-key"),
                              ("glm-5.3", "custom:77-api", "glm-key")):
        healed = canonical_custom_identity(base_url=RELAY, model=model)
        assert healed == entry
        assert resolve_runtime_provider(requested=healed, target_model=model)["api_key"] == key
    # A model no entry declares still lands on the URL's first entry, as before.
    assert canonical_custom_identity(base_url=RELAY, model="unlisted") == "custom:77-api"


def test_withheld_bare_custom_row_never_heals_onto_the_same_url_sibling(monkeypatch):
    """A bare ``custom`` model block with its own key beside another account's entry on the same URL
    stays bare on resume: no model lookup or URL fallback names the sibling (and its key)."""
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(json.dumps({
        "model": {"provider": "custom", "base_url": RELAY, "default": "own-model", "api_key": "own-key-1111"},
        "providers": {"second": {"api": RELAY, "api_key": "second-key-2222", "discover_models": False,
                                 "models": {"second-model": {}}}},
    }))
    for model in ("own-model", "second-model", None):
        assert canonical_custom_identity(base_url=RELAY, model=model) is None
        assert canonical_custom_identity(base_url=RELAY, model=model, requested="custom") is None
    assert canonical_custom_identity(base_url=RELAY, model="second-model", requested="custom:second") == "custom:second"


def test_bare_row_both_entries_serve_resumes_on_the_bare_blocks_own_account():
    """Both entries serve the row's model: the one holding the bare block's key is the account the
    live bare route runs on, so the heal names it, not the first in config order."""
    from hermes_constants import get_hermes_home

    entries = {name: {"api": RELAY, "api_key": f"{name}-key", "discover_models": False, "models": {"m": {}}}
               for name in ("first", "second")}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(
        {"model": {"provider": "custom", "base_url": RELAY, "default": "m", "api_key": "second-key"},
         "providers": entries}))

    assert resolve_runtime_provider(requested="custom")["api_key"] == "second-key"
    healed = canonical_custom_identity(base_url=RELAY, model="m")
    assert healed == "custom:second"
    assert resolve_runtime_provider(requested=healed, target_model="m")["api_key"] == "second-key"



def test_bare_row_on_entries_listing_no_models_resumes_on_the_bare_blocks_own_account():
    """Entries that list no models (the common config) or a model none lists: the URL fallback names
    the entry holding the bare block's key, the account the live bare route runs on."""
    from hermes_constants import get_hermes_home

    entries = {name: {"api": RELAY, "api_key": f"{name}-key", "discover_models": False} for name in ("first", "second")}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(
        {"model": {"provider": "custom", "base_url": RELAY, "default": "m", "api_key": "second-key"},
         "providers": entries}))

    assert resolve_runtime_provider(requested="custom")["api_key"] == "second-key"
    for model in ("m", "unlisted", None):
        assert canonical_custom_identity(base_url=RELAY, model=model) == "custom:second", model
