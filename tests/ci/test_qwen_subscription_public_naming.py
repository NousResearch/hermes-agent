"""Pins the Qwen Plus/Pro provider's public naming surface.

Every row below was a real gap once: the same provider reached a user under two
names, or under none at all. The desktop model pill rendered the raw id
`qwen-subscription` because PROVIDER_DISPLAY_NAMES had no key; onboarding sorted it
to the un-featured tail; nine locale copies of the discontinued-Qwen notice told a
Qwen Plus/Pro subscriber — whose login works — to go buy an API key; the zh-Hans
docs asserted the provider did not exist ("暂不支持", #156945); and the English quick
reference, the provider-family list and the bundled-plugin table listed `qwen-oauth`
while omitting `qwen-subscription`, so the provider was invisible to anyone reading
the tables instead of the section.

None of that was machine-checkable, which is why it shipped. These pins are the
check. If one fails you have two honest options: name the provider on that surface
the way the neighbouring row does, or prove the surface no longer reaches a user and
remove it from the list here in the same commit.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
ZH = "website/i18n/zh-Hans/docusaurus-plugin-content-docs/current"
LABEL = "Qwen Plus/Pro"

# rel path -> (strings that must appear, strings that must never appear)
DOC_SURFACES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "website/docs/integrations/providers.md": (
        (f"### {LABEL} (Qwen CLI login)", f"| **{LABEL}** |", "qwen-pro",
         "HERMES_QWEN_SUBSCRIPTION_BASE_URL", "aliases `qwen-plus`"),
        ("Qwen Plus (Qwen CLI login)",),
    ),
    "website/docs/getting-started/quickstart.md": ((f"| **{LABEL}** |", "qwen-pro"), ()),
    "website/docs/user-guide/features/fallback-providers.md": (
        (f"| {LABEL} subscription |", "qwen-pro"), ()),
    "website/docs/reference/cli-commands.md": (("qwen-subscription", "qwen-pro"), ()),
    "website/docs/reference/environment-variables.md": (
        ("HERMES_QWEN_SUBSCRIPTION_BASE_URL", LABEL), ()),
    "website/docs/developer-guide/provider-runtime.md": (("Qwen Plus/Pro (`qwen-subscription`)",), ()),
    "website/docs/developer-guide/model-provider-plugin.md": (
        ("plugins/model-providers/qwen-subscription/",), ()),
    f"{ZH}/integrations/providers.md": (
        (f"### {LABEL}（Qwen CLI 登录）", "`qwen-subscription`", "qwen-pro",
         "HERMES_QWEN_SUBSCRIPTION_BASE_URL"),
        ("暂不支持",),
    ),
    f"{ZH}/getting-started/quickstart.md": ((f"| **{LABEL}** |",), ()),
    f"{ZH}/user-guide/features/fallback-providers.md": ((f"| {LABEL} 订阅 |",), ()),
    f"{ZH}/reference/cli-commands.md": (("qwen-subscription",), ()),
    f"{ZH}/reference/environment-variables.md": (("HERMES_QWEN_SUBSCRIPTION_BASE_URL",), ()),
    f"{ZH}/developer-guide/model-provider-plugin.md": (
        ("plugins/model-providers/qwen-subscription/",), ()),
}


@pytest.mark.parametrize("rel", sorted(DOC_SURFACES))
def test_provider_is_named_on_every_doc_surface(rel: str) -> None:
    path = REPO / rel
    assert path.exists(), f"doc surface moved: {rel}"
    text = path.read_text(encoding="utf-8")
    must, must_not = DOC_SURFACES[rel]
    for needle in must:
        assert needle in text, f"{rel} no longer carries {needle!r}"
    for needle in must_not:
        assert needle not in text, f"{rel} reintroduced {needle!r}"


def test_desktop_provider_label_map_and_onboarding_order() -> None:
    """The pill/menu/filter fallback is the raw provider id, so the map entry is load-bearing."""
    labels = (REPO / "apps/desktop/src/lib/model-status-label.ts").read_text(encoding="utf-8")
    assert f"'qwen-subscription': '{LABEL}'" in labels, "desktop shows the raw id again"
    order = (REPO / "apps/desktop/src/components/onboarding/providers.tsx").read_text(encoding="utf-8")
    assert re.search(r"'qwen-subscription':\s*\d+", order), "qwen-subscription lost its onboarding slot"


def test_every_desktop_locale_notice_names_both_tiers() -> None:
    """A translation that still says only 'buy an API key' is a wrong answer in the user's language.

    Both halves are pinned: the plan pair, and the route that keeps working (the Qwen
    CLI login). Dropping either one leaves a subscriber reading "go buy an API key".
    """
    pat = re.compile(r"qwenOAuthDiscontinued:\s*\n[ \t]*(['\"])((?:\\.|(?!\1).)*)\1")
    i18n = REPO / "apps/desktop/src/i18n"
    seen = []
    for fn in sorted(i18n.glob("*.ts")):
        m = pat.search(fn.read_text(encoding="utf-8"))
        if m is not None:                      # types_onboarding.ts declares the key, it does not translate it
            seen.append(fn.name)
            value = m.group(2)
            assert LABEL in value, f"{fn.name}: the Qwen notice no longer names {LABEL!r}"
            # Every locale words the route with "CLI" except Arabic, which says سطر أوامر.
            assert ("CLI" in value or "سطر أوامر" in value), (
                f"{fn.name}: the notice no longer names the Qwen CLI login route: {value[:120]!r}")
    assert len(seen) >= 9, f"expected >=9 locale copies of the notice, found {len(seen)}: {seen}"


def test_cli_labels_name_both_tiers() -> None:
    from hermes_cli import providers, status_auth
    from hermes_cli import models_catalog_static as catalog

    assert providers.get_label("qwen-subscription") == f"{LABEL} (Qwen CLI login)"
    titles = [row[0] for row in status_auth._OAUTH_BLOCKS]
    assert LABEL in titles, f"hermes status row reverted: {titles}"
    qwen_group = catalog.PROVIDER_GROUPS["qwen"]
    assert LABEL in qwen_group[1], f"Qwen family blurb reverted: {qwen_group[1]!r}"
    assert "qwen-subscription" in qwen_group[2], "provider dropped out of the Qwen group"
    labels = {p.slug: p.label for p in catalog.CANONICAL_PROVIDERS}
    assert labels.get("qwen-subscription") == f"{LABEL} (Qwen CLI login)"


@pytest.mark.parametrize("rel", [
    "hermes_cli/auth.py", "hermes_cli/providers.py", "hermes_cli/doctor.py",
    "hermes_cli/status_auth.py", "hermes_cli/model_setup_flows.py",
    "hermes_cli/web_server_oauth.py", "hermes_cli/models_catalog_static.py",
    "hermes_cli/runtime_provider.py", "hermes_cli/auth_qwen_subscription.py",
    "plugins/model-providers/qwen-subscription/__init__.py",
    "plugins/model-providers/qwen-subscription/plugin.yaml",
])
def test_no_bare_plus_label_in_shipped_source(rel: str) -> None:
    """`Qwen Plus` alone is wrong copy for a Pro subscriber; the pair is Plus/Pro."""
    src = (REPO / rel).read_text(encoding="utf-8")
    hits = [(src[:m.start()].count("\n") + 1, src.splitlines()[src[:m.start()].count("\n")].strip()[:90])
            for m in re.finditer(r"Qwen Plus(?!(?: ?/ ?)?Pro)(?! or Pro)(?! 或)", src)]
    assert not hits, f"{rel} has Plus-only copy: {hits}"
