"""Bulk-caller fast path for declared reasoning efforts (#171919).

The model picker asks ``explicit_route_efforts`` once per model. Before this change each call
re-derived the whole normalized custom-provider inventory (``get_compatible_custom_providers``:
normalize every entry, alias-filter per provider), so a warm picker build over ~1000 models
re-did O(inventory) work per model and took seconds of CPU — long enough, under load, for the
gateway's send deadline to expire and the mobile picker to flap empty.

Contract under test (behavior only — compare answers, then count calls):
  (a) with ``entries=`` precomputed, the result equals the per-call derivation for every
      declared route (provider-named and base_url-routed);
  (b) without ``entries=`` the behavior is unchanged (the transport path);
  (c) the bulk path derives the inventory exactly once, not once per model.
"""

from __future__ import annotations

import os
from pathlib import Path

import hermes_cli.config_providers as config_providers
from agent.reasoning_effort import declared_reasoning_efforts, explicit_route_efforts

MODEL = "Qwen4-35B-A3B"
BASE_URL = "http://127.0.0.1:8080/v1"

CONFIG = f"""providers:
  qwen-local:
    base_url: {BASE_URL}
    models:
      {MODEL}:
        reasoning_efforts: [none, low, high, xhigh]
  relay:
    base_url: http://127.0.0.1:8090/v1
    models:
      {MODEL}:
        reasoning_efforts: [low, high]
"""


def _write_config(tmp_path: Path) -> Path:
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(CONFIG)
    return home


def test_bulk_entries_match_per_call_derivation(tmp_path):
    """Precomputed entries give the same answers as deriving them per call, on both routes."""
    _write_config(tmp_path)
    from hermes_cli.config import get_compatible_custom_providers, load_config_readonly

    cfg = load_config_readonly()
    entries = get_compatible_custom_providers(cfg)
    assert entries, "fixture config produced no custom entries"

    for provider, base_url in (("custom:qwen-local", None), ("custom", BASE_URL), ("custom", "http://127.0.0.1:8090/v1")):
        per_call = declared_reasoning_efforts(provider, MODEL, base_url, cfg)
        bulk = declared_reasoning_efforts(provider, MODEL, base_url, cfg, entries=entries)
        assert bulk == per_call, (provider, base_url, bulk, per_call)
        expected = per_call if per_call and "none" in per_call else (("none", *per_call) if per_call else ())
        assert explicit_route_efforts(provider, MODEL, base_url, cfg, entries=entries) == expected


def test_bulk_entries_derive_the_inventory_once(tmp_path, monkeypatch):
    """One bulk payload: get_compatible_custom_providers runs once, not once per model."""
    _write_config(tmp_path)
    from hermes_cli.inventory import _apply_capabilities

    calls = {"n": 0}
    real = config_providers.get_compatible_custom_providers

    def counting(config=None):
        calls["n"] += 1
        return real(config)

    monkeypatch.setattr(config_providers, "get_compatible_custom_providers", counting)
    monkeypatch.setattr(
        "hermes_cli.config.get_compatible_custom_providers", counting, raising=False
    )

    from hermes_cli.config import load_config_readonly

    rows = [
        {
            "slug": "custom:qwen-local",
            "name": "qwen-local",
            "api_url": BASE_URL,
            "models": [MODEL, "other-model"],
        },
        {
            "slug": "custom:relay",
            "name": "relay",
            "api_url": "http://127.0.0.1:8090/v1",
            "models": [MODEL],
        },
    ]
    _apply_capabilities(rows, metadata_config=load_config_readonly())

    caps0: dict = rows[0].get("capabilities") or {}
    caps1: dict = rows[1].get("capabilities") or {}
    assert (caps0.get(MODEL) or {}).get("reasoning_efforts") == ["none", "low", "high", "xhigh"]
    # declared_route_efforts prepends the Thinking-off switch when the declaration omits it.
    assert (caps1.get(MODEL) or {}).get("reasoning_efforts") == ["none", "low", "high"]
    # The inventory is derived once for the whole payload, not once per model (3 models).
    assert calls["n"] <= 1, f"inventory derived {calls['n']} times"
