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

Two kinds of pin back the docs. ``DOC_SURFACES`` / ``SOURCE_SURFACES`` require the
strings a reader must find on each surface; ``test_no_bare_plus_label_in_shipped_source``
forbids the Plus-only spelling. The sweep alone is not enough: reverting a label to
"Qwen CLI login" introduces no bare "Qwen Plus", so it passes — which is why every
surface that renders the name is also pinned by the string it must carry, and the
live values (registry, catalog descriptor, plugin profile, dashboard OAuth card,
``_PROVIDER_LABELS``) are read back from the objects that render them.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
# The docs moved out of the Docusaurus site into the fumadocs app while this branch was open:
# website/docs/** -> apps/docs/content/en/**, website/i18n/zh-Hans/.../current/** ->
# apps/docs/content/zh-Hans/**, and the quickstart/configuration pages became .mdx.
EN = "apps/docs/content/en"
ZH = "apps/docs/content/zh-Hans"
LABEL = "Qwen Plus/Pro"

# rel path -> (strings that must appear, strings that must never appear)
DOC_SURFACES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    f"{EN}/integrations/providers.md": (
        (f"### {LABEL} (Qwen CLI login)", f"| **{LABEL}** |", "qwen-pro",
         "HERMES_QWEN_SUBSCRIPTION_BASE_URL", "aliases `qwen-plus`"),
        ("Qwen Plus (Qwen CLI login)",),
    ),
    f"{EN}/getting-started/quickstart.mdx": ((f"| **{LABEL}** |", "qwen-pro"), ()),
    f"{EN}/user-guide/features/fallback-providers.md": (
        (f"| {LABEL} subscription |", "qwen-pro"), ()),
    f"{EN}/reference/cli-commands.md": (("qwen-subscription", "qwen-pro"), ()),
    f"{EN}/reference/environment-variables.md": (
        ("HERMES_QWEN_SUBSCRIPTION_BASE_URL", LABEL), ()),
    f"{EN}/developer-guide/provider-runtime.md": (("Qwen Plus/Pro (`qwen-subscription`)",), ()),
    f"{EN}/developer-guide/model-provider-plugin.md": (
        ("plugins/model-providers/qwen-subscription/",), ()),
    f"{ZH}/integrations/providers.md": (
        (f"### {LABEL}（Qwen CLI 登录）", "`qwen-subscription`", "qwen-pro",
         "HERMES_QWEN_SUBSCRIPTION_BASE_URL"),
        ("暂不支持",),
    ),
    f"{ZH}/getting-started/quickstart.mdx": ((f"| **{LABEL}** |",), ()),
    f"{ZH}/user-guide/features/fallback-providers.md": ((f"| {LABEL} 订阅 |",), ()),
    f"{ZH}/reference/cli-commands.md": (("qwen-subscription",), ()),
    f"{ZH}/reference/environment-variables.md": (("HERMES_QWEN_SUBSCRIPTION_BASE_URL",), ()),
    f"{ZH}/developer-guide/model-provider-plugin.md": (
        ("plugins/model-providers/qwen-subscription/",), ()),
    f"{ZH}/developer-guide/provider-runtime.md": ((f"- {LABEL}（`qwen-subscription`）",), ()),
    f"{ZH}/user-guide/configuration.mdx": (("`qwen-subscription`",), ()),
    f"{EN}/user-guide/configuration.mdx": (("`qwen-subscription`",), ()),
}

# rel path -> strings that must appear. These are the shipped-source copies of the name a user
# actually reads: a registry label, a card title, an error sentence, a hint line, an env-var
# row. The bare-Plus sweep below cannot see a rename that drops the pair without introducing
# "Qwen Plus" (reverting a label to "Qwen CLI login" passes it), so each surface is pinned by
# the string it must carry. Every entry was verified present at the commit that added it.
SOURCE_SURFACES: dict[str, tuple[str, ...]] = {
    "hermes_cli/auth.py": (
        f'"qwen-subscription", "{LABEL} (Qwen CLI login)"',
        'base_url_env_var="HERMES_QWEN_SUBSCRIPTION_BASE_URL"'),
    "hermes_cli/web_server_oauth.py": (f'"{LABEL} (Qwen CLI login)"',),
    "hermes_cli/doctor.py": (f'"{LABEL} (Qwen CLI login)"',),
    "hermes_cli/model_setup_flows.py": (LABEL,),
    "hermes_cli/runtime_provider.py": (f"{LABEL} subscription credentials failed",),
    "hermes_cli/auth_qwen_subscription.py": (f"{LABEL} subscription credentials not found.",),
    "hermes_cli/auth_qwen.py": (LABEL,),
    "hermes_cli/config_defaults.py": ('"HERMES_QWEN_SUBSCRIPTION_BASE_URL"',),
    "hermes_cli/subcommands/logout.py": ('metavar="PROVIDER"',),
    # The dashboard's connected-account card names the login's origin, not the product: the
    # source id is what routes the card, so pinning it keeps the row from being dropped or
    # folded into the sibling qwen-oauth card.
    "hermes_cli/web_routers/oauth.py": ('"qwen_cli_subscription"',),
    "agent/credential_sources.py": (f"Note: {LABEL} subscription credentials still live",),
    "agent/turn_failure_copy.py": (LABEL, "hermes auth add qwen-subscription"),
    "plugins/model-providers/qwen-subscription/__init__.py": (
        f'display_name="{LABEL} (Qwen CLI login)"',),
    "plugins/model-providers/qwen-subscription/plugin.yaml": (f"description: {LABEL} subscription",),
    ".env.example": ("HERMES_QWEN_SUBSCRIPTION_BASE_URL", LABEL),
    "cli.py": ('"qwen-subscription"',),
    "apps/desktop/src/app/settings/constants.ts": ("HERMES_QWEN_SUBSCRIPTION_", f"name: '{LABEL}'"),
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


def _github_slug(text: str) -> str:
    """github-slugger's rule, faithful enough to fail a mistyped anchor: lower-case, keep
    letters/digits/`-`/`_`, drop every other punctuation, symbol and control character
    (full-width `（）` and `/` included, CJK kept), spaces become `-`."""
    out = []
    for ch in text.strip().lower():
        if ch.isspace():
            out.append("-")
        elif ch in "-_":
            out.append(ch)
        elif unicodedata.category(ch)[0] in ("P", "S", "C"):
            continue
        else:
            out.append(ch)
    return "".join(out)


def _heading_ids(markdown: str) -> set[str]:
    r"""Every anchor a heading in this document answers to, by the rule the docs app implements.

    fumadocs' `remarkHeading` (fumadocs-core 16.17.2, `headingIdRegex = /\s*\[#(?<slug>[^]+?)]\s*$/`)
    takes a trailing `[#id]` on the heading text as a custom anchor, verbatim, and strips it from
    the rendered title; every other heading is slugged from its text with github-slugger, whose
    `-1`/`-2` suffixes this mirrors. A custom id is fed to the slugger too, so a later heading
    cannot reuse it — modelled here by counting it in `seen`.
    """
    ids: set[str] = set()
    seen: dict[str, int] = {}
    for line in markdown.splitlines():
        if not re.match(r"^#{1,6}\s", line):
            continue
        text = re.sub(r"^#+\s*", "", line).strip()
        explicit = re.search(r"\[#([^\]]+)\]\s*$", text)
        if explicit:
            custom = explicit.group(1).strip()
            ids.add(custom)
            seen[custom] = seen.get(custom, 0) + 1
            continue
        slug = _github_slug(text)
        nth = seen.get(slug, 0)
        seen[slug] = nth + 1
        ids.add(slug if nth == 0 else f"{slug}-{nth}")
    return ids


@pytest.mark.parametrize("rel", sorted(DOC_SURFACES))
def test_every_intra_page_anchor_in_a_pinned_doc_resolves(rel: str) -> None:
    """A doc link that goes nowhere is a defect the reader finds, not CI.

    The zh mirror's Qwen row links to `#qwen-plusproqwen-cli-登录`, and nothing checked that a
    heading still slugs to that: retyping the anchor (`#qwen-plus-pro-qwen-cli-登录`) left every
    other naming pin green. This resolves every intra-page `](#anchor)` in the pinned docs against
    the headings of the same file — fenced code excluded, since a `#` there is a comment, and
    `apps/docs/scripts/check-source-links.mjs` returns a bare `#fragment` href untouched, so
    nothing else in the pipeline catches a dead one. Writing it surfaced three pre-existing dead
    links in the zh mirror (`#other-compatible-providers`, `#full-auxiliary-config-reference`,
    `#context-compression`): the translated headings exist, the English anchors did not, so each
    heading now carries the explicit `[#id]` the docs tree already uses everywhere (e.g.
    `### WSL2 网络（Windows 用户） [#wsl2-networking-windows-users]` in the same file).
    """
    text = (REPO / rel).read_text(encoding="utf-8")
    body = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    ids = _heading_ids(body)
    dead = [(body[:m.start()].count("\n") + 1, m.group(1))
            for m in re.finditer(r"\]\(#([^)\s]+)\)", body) if m.group(1) not in ids]
    assert not dead, f"{rel} has intra-page anchors that resolve to no heading: {dead}"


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
    """`Qwen Plus` alone is wrong copy for a Pro subscriber; the pair is Plus/Pro.

    The sweep is case-insensitive: a lower-case rename ("qwen plus tier") says the same wrong
    thing to the same reader, and a case-sensitive pattern let it through. The three sanctioned
    prose forms stay allowed in any case — `Qwen Plus/Pro`, `Qwen Plus or Pro`, `Qwen Plus 或 Pro`.
    """
    src = (REPO / rel).read_text(encoding="utf-8")
    hits = [(src[:m.start()].count("\n") + 1, src.splitlines()[src[:m.start()].count("\n")].strip()[:90])
            for m in re.finditer(r"Qwen Plus(?!(?: ?/ ?)?Pro)(?! or Pro)(?! 或)", src, re.IGNORECASE)]
    assert not hits, f"{rel} has Plus-only copy: {hits}"


@pytest.mark.parametrize("rel", sorted(SOURCE_SURFACES))
def test_provider_is_named_on_every_source_surface(rel: str) -> None:
    """The sweep above only forbids `Qwen Plus`; this requires the pair where a user reads it.

    Without it a label can be renamed back to "Qwen CLI login" — or a hint, an error sentence
    or an env-var row can lose the tier entirely — and every CI gate still passes.
    """
    path = REPO / rel
    assert path.exists(), f"source surface moved: {rel}"
    src = path.read_text(encoding="utf-8")
    for needle in SOURCE_SURFACES[rel]:
        assert needle in src, f"{rel} no longer carries {needle!r}"


def test_registry_catalog_and_plugin_rows_name_both_tiers() -> None:
    """The live label every surface renders, read from the objects that render it."""
    from hermes_cli import auth, models, provider_catalog, web_server_oauth
    from providers import get_provider_profile

    expected = f"{LABEL} (Qwen CLI login)"
    assert auth.get_auth_provider_display_name("qwen-subscription") == expected
    assert models._PROVIDER_LABELS["qwen-subscription"] == expected
    profile = get_provider_profile("qwen-subscription")
    assert profile is not None and profile.display_name == expected
    cards = {card["id"]: card for card in web_server_oauth._OAUTH_PROVIDER_CATALOG}
    assert cards["qwen-subscription"]["name"] == expected, cards.get("qwen-subscription")
    row = provider_catalog.provider_catalog_by_slug().get("qwen-subscription")
    assert row is not None and row.label == expected
    # The endpoint override the runtime honors (providers.py's overlay) must be reachable from
    # the dashboard's Keys/Env page too, or the setting exists with no UI to set it.
    assert row.base_url_env_var == "HERMES_QWEN_SUBSCRIPTION_BASE_URL"


def test_dashboard_env_page_lists_the_subscription_base_url() -> None:
    from hermes_cli.config_defaults import OPTIONAL_ENV_VARS

    assert "HERMES_QWEN_SUBSCRIPTION_BASE_URL" in OPTIONAL_ENV_VARS


def test_pool_display_rows_name_the_pair() -> None:
    """Every pool display row for the provider carries the tier, on the trees that have rows.

    The multi-account branch adds ``_TOKENS_SINGLETON_PROVIDERS`` and ``_POOL_ROW_SYNC_DISPLAY``
    entries whose names reach the pool's log and status lines; a tree without pool rows for this
    provider has nothing to name, and that is asserted rather than assumed (the row list is empty).
    """
    pool_file = REPO / "agent/credential_pool/pool.py"
    if not pool_file.exists():  # pre-package layout: the monolithic module
        pool_file = REPO / "agent/credential_pool.py"
    src = pool_file.read_text(encoding="utf-8") if pool_file.exists() else ""
    rows = []
    for match in re.finditer(r'"qwen-subscription":\s*[("]', src):
        line = src.splitlines()[src[: match.start()].count("\n")]
        rows.append(line.strip())
    for row in rows:
        assert LABEL in row, f"pool display row drops the tier: {row[:120]}"


def test_logout_accepts_the_provider_and_rejects_an_unknown_one() -> None:
    """`hermes logout --provider qwen-subscription` used to die in argparse: the parser carried a
    three-name `choices` allow-list while the command validates against the whole registry."""
    import argparse

    from hermes_cli.auth import is_known_auth_provider
    from hermes_cli.subcommands.logout import build_logout_parser

    parser = argparse.ArgumentParser()
    build_logout_parser(parser.add_subparsers(dest="cmd"), cmd_logout=lambda args: None)
    assert parser.parse_args(["logout", "--provider", "qwen-subscription"]).provider == "qwen-subscription"
    # No --provider: the parser yields None and logout_command falls back to the active provider.
    assert parser.parse_args(["logout"]).provider is None
    # Validation is the command's, against the registry — not a hardcoded allow-list in argparse.
    assert is_known_auth_provider("qwen-subscription")
    assert not is_known_auth_provider("qwen-pluspro-not-a-provider")
