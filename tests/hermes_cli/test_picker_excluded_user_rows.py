"""Regression tests: ``excluded_providers`` must hide ``providers:`` rows too.

``model_catalog.excluded_providers`` documents (see the design comment in
``list_authenticated_providers``) that a single entry hides the provider "under
every key it surfaces as". Built-in (section 1), overlay (section 2) and
custom_providers (section 4) rows all route their seen/excluded check through
the module-level ``_skip`` helper, but the section-3 pass that emits rows from
the config ``providers:`` block only checked ``seen_slugs`` — so an excluded
user-configured provider still surfaced in the picker.
"""

import hermes_cli.providers as providers_mod
import pytest
from hermes_cli.model_switch import list_authenticated_providers


@pytest.fixture(autouse=True)
def _offline_picker(monkeypatch):
    """Keep the fixtures independent of models.dev, overlays and local model servers."""
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr(providers_mod, "HERMES_OVERLAYS", {})
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        "hermes_cli.models.cached_provider_model_ids", lambda *_a, **_kw: []
    )
    monkeypatch.setattr(
        "hermes_cli.models.provider_model_ids", lambda *_a, **_kw: []
    )


def _user_providers():
    return {
        "alpha": {
            "base_url": "https://alpha.example.com/v1",
            "api_key": "sk-alpha",
            "model": "alpha-1",
            "discover_models": False,
        },
        "beta": {
            "name": "Beta Display",
            "base_url": "https://beta.example.com/v1",
            "api_key": "sk-beta",
            "model": "beta-1",
            "discover_models": False,
        },
    }


def _rows(excluded_providers):
    return list_authenticated_providers(
        current_provider="alpha",
        current_base_url="https://alpha.example.com/v1",
        user_providers=_user_providers(),
        custom_providers=[],
        max_models=50,
        probe_custom_providers=False,
        excluded_providers=excluded_providers,
    )


def test_excluded_providers_hides_user_provider_row(monkeypatch):
    """``excluded_providers=['beta']`` drops the ``providers:`` beta row, keeps alpha."""
    rows = _rows(["beta"])
    slugs = [p["slug"] for p in rows]
    assert "alpha" in slugs, f"non-excluded user provider lost: {slugs}"
    assert "beta" not in slugs, (
        "excluded_providers=['beta'] must hide the providers: beta row"
    )


def test_excluded_providers_matches_case_and_whitespace_variant():
    """The excluded set is normalized (strip+lower); user rows must honor the same."""
    slugs = [p["slug"] for p in _rows([" BETA "])]
    assert "alpha" in slugs
    assert "beta" not in slugs, (
        "excluded_providers=[' BETA '] must hide the providers: beta row"
    )


def test_empty_excluded_keeps_all_user_provider_rows():
    """Guard: with no exclusions both configured rows still surface (no behavior change)."""
    slugs = [p["slug"] for p in _rows([])]
    assert "alpha" in slugs
    assert "beta" in slugs


def _compatible_view(excluded_providers):
    """``providers:`` entries also surface through ``get_compatible_custom_providers``
    (section 4) as ``custom:<key>`` rows — the exclusion must reach that twin too."""
    from hermes_cli.config_providers import providers_dict_to_custom_providers

    return list_authenticated_providers(
        current_provider="alpha",
        current_base_url="https://alpha.example.com/v1",
        user_providers={},
        custom_providers=providers_dict_to_custom_providers(_user_providers()),
        max_models=50,
        probe_custom_providers=False,
        excluded_providers=excluded_providers,
    )


def test_excluded_providers_hides_compatible_view_custom_twin():
    """``excluded_providers=['beta']`` hides the ``custom:beta`` twin of a providers: entry."""
    baseline = [p["slug"] for p in _compatible_view([])]
    assert "custom:beta" in baseline, (
        f"sanity: compatible view must emit the custom:beta row when nothing is excluded: {baseline}"
    )
    slugs = [p["slug"] for p in _compatible_view(["beta"])]
    assert "custom:alpha" in slugs
    assert "custom:beta" not in slugs, (
        "excluded_providers=['beta'] must hide the custom:beta compatible-view twin"
    )


def _both_views(excluded_providers):
    """Pass both views together like ``load_picker_context`` / inventory does:
    the raw ``providers:`` mapping plus ``get_compatible_custom_providers`` (which
    turns it into ``custom:<key>`` entries for section 4)."""
    from hermes_cli.config import get_compatible_custom_providers

    user_providers = _user_providers()
    return list_authenticated_providers(
        current_provider="alpha",
        current_base_url="https://alpha.example.com/v1",
        user_providers=user_providers,
        custom_providers=get_compatible_custom_providers({"providers": user_providers}),
        max_models=50,
        probe_custom_providers=False,
        excluded_providers=excluded_providers,
    )


@pytest.mark.parametrize(
    "exclusion",
    ["custom:beta", "beta display", "custom:beta-display"],
    ids=["custom-key", "display-name", "custom-display-name"],
)
def test_excluded_providers_matches_all_aliases_across_both_views(exclusion):
    """A distinct display name and ``custom:`` identities must both be honored.

    The section-3 guard used to check only the raw config key (``beta``) and the
    section-4 guard only the raw name/key pair, so exclusions such as
    ``custom:beta`` or ``beta display`` leaked the row through one view or the
    other. With both views supplied together (as inventory does), no identity of
    the excluded provider may survive in either view.
    """
    baseline = [p["slug"] for p in _both_views([])]
    assert "alpha" in baseline
    assert "beta" in baseline, f"sanity: baseline must include the providers: beta row: {baseline}"

    rows = _both_views([exclusion])
    slugs = [p["slug"] for p in rows]
    assert "alpha" in slugs, f"non-excluded user provider lost: {slugs}"
    assert "beta" not in slugs, f"{exclusion!r} must hide the beta providers: row: {slugs}"
    assert "custom:beta" not in slugs, (
        f"{exclusion!r} must hide the custom:beta compatible-view twin: {slugs}"
    )
    assert not any(p.get("name") == "Beta Display" for p in rows), (
        f"{exclusion!r} must hide the Beta Display row: {rows}"
    )


@pytest.mark.parametrize("exclusion", ["custom", "custom:custom"])
def test_excluded_providers_hides_bare_custom_endpoint_row(exclusion):
    """Bare ``model.provider: custom`` + ``model.base_url`` must honor exclusions too."""
    kwargs = {
        "current_provider": "custom",
        "current_base_url": "https://bare.example.com/v1",
        "current_model": "bare-1",
        "user_providers": {},
        "custom_providers": [],
        "max_models": 50,
        "probe_custom_providers": False,
    }
    baseline = list_authenticated_providers(**kwargs)
    assert any(p["slug"] == "custom" for p in baseline), (
        f"sanity: bare custom row must appear when nothing is excluded: {baseline}"
    )
    rows = list_authenticated_providers(**kwargs, excluded_providers=[exclusion])
    assert not any(p["slug"] == "custom" for p in rows), (
        f"excluded_providers=[{exclusion!r}] must hide the bare custom row"
    )
