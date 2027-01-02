"""The picker's sections overlap, but one list checks a provider's login once. Regression for #164566."""
import json
from collections import Counter

import pytest

from hermes_cli import model_switch_providers as picker
from hermes_constants import get_hermes_home


@pytest.fixture
def checks(monkeypatch):
    """Count real login checks per provider. deepseek's only key is dead, so every section turns it down."""
    dead = {"id": "a", "label": "old", "auth_type": "api_key", "source": "manual", "priority": 0,
            "access_token": "unused", "last_status": "dead"}
    (get_hermes_home() / "auth.json").write_text(
        json.dumps({"version": 1, "providers": {}, "credential_pool": {"deepseek": [dead]}}), encoding="utf-8")
    monkeypatch.setattr("agent.models_dev.fetch_models_dev",
                        lambda *a, **k: {"deepseek": {"env": ["DEEPSEEK_API_KEY"], "models": {}}})
    counts: Counter = Counter()
    real = picker._credential_pool_is_usable

    def counted(provider, **kwargs):
        counts[provider] += 1
        return real(provider, **kwargs)

    monkeypatch.setattr(picker, "_credential_pool_is_usable", counted)
    return counts


def _list_rows():
    return picker.list_authenticated_providers(for_picker=True, non_blocking_catalogs=True)


def _prefetch_scan():
    return picker._collect_authed_provider_slugs({"deepseek": {"env": ["DEEPSEEK_API_KEY"]}}, {}, [])


@pytest.mark.parametrize("scan", [_list_rows, _prefetch_scan])
def test_one_scan_checks_each_login_once(checks, scan):
    scan()
    assert checks["deepseek"] == 1
    assert {slug: n for slug, n in checks.items() if n > 1} == {}


def test_next_list_sees_a_new_login(checks):
    assert "deepseek" not in {row["slug"] for row in _list_rows()}
    live = {"id": "b", "label": "new", "auth_type": "api_key", "source": "manual", "priority": 0,
            "access_token": "unused"}
    (get_hermes_home() / "auth.json").write_text(
        json.dumps({"version": 1, "providers": {}, "credential_pool": {"deepseek": [live]}}), encoding="utf-8")
    assert "deepseek" in {row["slug"] for row in _list_rows()}
