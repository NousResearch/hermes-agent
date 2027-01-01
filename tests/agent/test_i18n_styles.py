"""Styled runs of a rendered reply: only the template's own marks style anything."""
import re
import string
from types import SimpleNamespace

import pytest

from agent import account_usage_nous
from agent.i18n import SUPPORTED_LANGUAGES, _load_catalog, t
from agent.i18n_styles import capture_styles

HOSTILE = "**b** _i_ `c` [x](https://e.com) ![p](u) {0}"
SECTIONS = ("gateway.usage.", "gateway.status.", "gateway.title.", "gateway.personality.")


def test_a_users_text_is_never_styled_and_the_plain_text_is_unchanged():
    want = t("gateway.status.title", title=HOSTILE)
    with capture_styles() as styles:
        text = t("gateway.status.title", title=HOSTILE)
    assert styles.plain(text) == want
    assert styles.segments(text) == [{"text": "Title:", "style": "strong"}, {"text": f" {HOSTILE}"}]
    assert t("gateway.status.title", title="x") == "**Title:** x"  # nothing leaks past the capture


@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_every_language_loses_all_its_marks_and_no_words(lang):
    catalog = {k: v for k, v in _load_catalog(lang).items() if k.startswith(SECTIONS) and isinstance(v, str)}
    assert catalog
    for key, template in catalog.items():
        names = {name for _, name, _, _ in string.Formatter().parse(template) if name}
        values = dict.fromkeys(names, "VALUE")
        with capture_styles() as styles:
            text = t(key, lang=lang, **values)
        shown = "".join(run["text"] for run in styles.segments(text))
        assert styles.plain(text) == t(key, lang=lang, **values), key
        assert "**" not in shown and "`" not in shown and not re.search(r"(?<!\w)_|_(?!\w)", shown), (key, shown)


def test_the_top_up_address_is_the_only_link_of_usage(monkeypatch):
    url = "https://portal.example.com/billing?topup=open"
    account = SimpleNamespace(
        logged_in=True, paid_service_access=True, usage_window=None,
        paid_service_access_info=SimpleNamespace(
            purchased_credits_remaining=1.0, subscription_credits_remaining=18.0, total_usable_credits=19.0),
        subscription=SimpleNamespace(
            plan="www.example.com", monthly_credits=20.0, credits_remaining=18.0, rollover_credits=0,
            current_period_end=None))
    monkeypatch.setattr("hermes_cli.nous_account.nous_portal_topup_url", lambda info: url)
    monkeypatch.setattr(account_usage_nous, "_nous_logged_in", lambda: True)
    monkeypatch.setattr(account_usage_nous, "_fetch_portal_account", lambda *a, **kw: account)

    want = account_usage_nous.nous_usage_lines(nous_route=True, markdown=True)
    with capture_styles() as styles:
        text = "\n".join(account_usage_nous.nous_usage_lines(nous_route=True, markdown=True))
    assert styles.plain(text) == "\n".join(want)
    assert f"Top up: {url}" in want
    assert [run["text"] for run in styles.segments(text) if run.get("style") == "link"] == [url]
