"""Regression tests for the Kimi Coding Plan static fallback catalog (#176304)."""

from hermes_cli.models_catalog_static import _PROVIDER_MODELS


# Coding Plan IDs that belong in the static floor (bare "k3" is supplied by live
# discovery so legacy Moonshot endpoints on the same profile never advertise it).
STATIC_CODING_PLAN_IDS = [
    "k3.2-flash",
    "k3.1-pro",
    "k3.1-pro-highspeed",
    "k3-256k",
    "kimi-for-coding",
    "kimi-for-coding-highspeed",
]

OPEN_PLATFORM_ONLY_IDS = [
    "kimi-k3",
    "kimi-k2.7-code",
    "kimi-k2.7-code-highspeed",
    "kimi-k2.6",
    "kimi-k2.5",
    "kimi-k2-thinking",
    "kimi-k2-thinking-turbo",
    "kimi-k2-turbo-preview",
    "kimi-k2-0905-preview",
]


def test_static_fallback_lists_coding_plan_ids_including_k3_2_flash():
    catalog = list(_PROVIDER_MODELS["kimi-coding"])
    assert catalog == STATIC_CODING_PLAN_IDS
    assert "k3.2-flash" in catalog
    assert "k3.1-pro" in catalog


def test_static_fallback_excludes_open_platform_slugs_and_bare_k3():
    catalog = list(_PROVIDER_MODELS["kimi-coding"])
    for leaked in [*OPEN_PLATFORM_ONLY_IDS, "k3"]:
        assert leaked not in catalog


def test_static_fallback_has_no_duplicates():
    catalog = list(_PROVIDER_MODELS["kimi-coding"])
    assert len(catalog) == len(set(catalog))
    assert all(isinstance(m, str) and m.strip() for m in catalog)
