"""Pins the Qwen Plus/Pro provider's public naming surface.

Every row below was a real gap once: the same provider reached a user under two
names, or under none at all. The documentation surfaces must name the pair
``Qwen Plus/Pro`` and the ``qwen-subscription`` id; the live objects that render
the label (registry, catalog descriptor, plugin profile, dashboard OAuth card,
``_PROVIDER_LABELS``) must carry it too, and these pins read them back from the
objects themselves.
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
         "QWEN_SUBSCRIPTION_BASE_URL", "aliases `qwen-plus`"),
        ("Qwen Plus (Qwen CLI login)",),
    ),
    f"{EN}/getting-started/quickstart.mdx": ((f"| **{LABEL}** |", "qwen-pro"), ()),
    f"{EN}/user-guide/features/fallback-providers.md": (
        (f"| {LABEL} subscription |", "qwen-pro"), ()),
    f"{EN}/reference/cli-commands.md": (("qwen-subscription", "qwen-pro"), ()),
    f"{EN}/reference/environment-variables.md": (
        ("QWEN_SUBSCRIPTION_BASE_URL", LABEL), ()),
    f"{EN}/developer-guide/provider-runtime.md": (("Qwen Plus/Pro (`qwen-subscription`)",), ()),
    f"{EN}/developer-guide/model-provider-plugin.md": (
        ("plugins/model-providers/qwen-subscription/",), ()),
    f"{ZH}/integrations/providers.md": (
        (f"### {LABEL}（Qwen CLI 登录）", "`qwen-subscription`", "qwen-pro",
         "QWEN_SUBSCRIPTION_BASE_URL"),
        ("暂不支持",),
    ),
    f"{ZH}/getting-started/quickstart.mdx": ((f"| **{LABEL}** |",), ()),
    f"{ZH}/user-guide/features/fallback-providers.md": ((f"| {LABEL} 订阅 |",), ()),
    f"{ZH}/reference/cli-commands.md": (("qwen-subscription",), ()),
    f"{ZH}/reference/environment-variables.md": (("QWEN_SUBSCRIPTION_BASE_URL",), ()),
    f"{ZH}/developer-guide/model-provider-plugin.md": (
        ("plugins/model-providers/qwen-subscription/",), ()),
    f"{ZH}/developer-guide/provider-runtime.md": ((f"- {LABEL}（`qwen-subscription`）",), ()),
    f"{ZH}/user-guide/configuration.mdx": (("`qwen-subscription`",), ()),
    f"{EN}/user-guide/configuration.mdx": (("`qwen-subscription`",), ()),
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
    assert row.base_url_env_var == "QWEN_SUBSCRIPTION_BASE_URL"


def test_dashboard_env_page_lists_the_subscription_base_url() -> None:
    from hermes_cli.config_defaults import OPTIONAL_ENV_VARS

    assert "QWEN_SUBSCRIPTION_BASE_URL" in OPTIONAL_ENV_VARS


def test_env_example_names_the_subscription_base_url_override() -> None:
    """The copy-paste example must name the variable the runtime reads (QWEN_SUBSCRIPTION_BASE_URL)."""
    text = (REPO / ".env.example").read_text(encoding="utf-8")
    assert "QWEN_SUBSCRIPTION_BASE_URL=" in text
    assert "HERMES_QWEN_SUBSCRIPTION_BASE_URL" not in text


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
