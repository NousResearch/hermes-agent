"""``plain_preview``: a Markdown reply as one plain line, from the full text or from an old stored preview."""
import pytest

from gateway.text_preview import plain_preview

BRIEF = ("## Overnight summary\n\n**3 pull requests** need you today:\n\n"
         "- **Checkout retry** ([#412](https://example.com/412)): one approval left\n"
         "- `billing-sync` is red on `main` since 02:14\n- Docs refresh is ready\n\n"
         "| Repo | Open | Failing |\n|---|:-:|---|\n| shop | 12 | 1 |\n| docs | 3 | |\n")
STORED = " ".join(BRIEF.split())


@pytest.mark.parametrize("markdown,full,stored", [
    (BRIEF,
     "Overnight summary. 3 pull requests need you today: Checkout retry (#412): one approval left. billing-sync is red "
     "on main since 02:14. Docs refresh is ready. shop: Open 12, Failing 1; docs: Open 3",
     "Overnight summary 3 pull requests need you today: Checkout retry (#412): one approval left - billing-sync is red "
     "on main since 02:14 - Docs refresh is ready. shop: Open 12, Failing 1; docs: Open 3"),
    ("**CI digest** - `main` is green.\n\n1. `desktop` passed\n2. `gateway` passed",
     "CI digest - main is green. 1. desktop passed. 2. gateway passed",
     "CI digest - main is green. 1. desktop passed 2. gateway passed"),
    ("# Prices\n| Item | Price |\n|---|---|\n| Tea | $4.50 |\n\n> Up *3%* on `last_week`",
     "Prices. Tea: $4.50. Up 3% on last_week", "Prices. Tea: $4.50. Up 3% on last_week"),
    ("Done:\n- [x] ***ship*** it\n- [ ] ~~old~~ _new_\n\n---\n\n![chart](https://e.com/c_d.png)",
     "Done: ship it. old new. chart", "Done: ship it. old new. chart"),
    ("```python\nrun(a_b_c, **opts)\n```\nran", "run(a_b_c, **opts) ran", "python run(a_b_c, **opts) ran"),
    ("价格**上涨**了，见[报告](https://e.com/a_(b))", "价格上涨了，见报告", "价格上涨了，见报告"),
    ("## Сводка\nВсё __хорошо__", "Сводка Всё хорошо", "Сводка Всё хорошо"),
])
def test_markdown_reads_as_plain_text(markdown, full, stored):
    assert plain_preview(markdown) == full
    assert plain_preview(" ".join(markdown.split()), collapsed=True) == stored


@pytest.mark.parametrize("text", [
    "snake_case, _private_name and __init__.py", "2 * 3 * 4 = 24, 5*3, x**2 and y**3", "C# and F# fixed #412 (# 3)",
    "a|b or a | b", "src/*.py, lib/*.ts, **/*.md, src/**/*.py and lib/**/*.ts", "C:\\_tmp\\*.log and D:\\*.log",
    "https://x.com/_foo_/a_b_c?q=__x__ is up", "$5 - $10, -3%, well-known, 1 > 0", "f(*args, **kwargs)",
    "at 0 9 * * 1 and */5 * * * 2", "arr[0](x), [WIP] and <name>", "Rated 5* and 4*, *required", "東京 - 晴れ、最高 12℃",
])
def test_ordinary_text_is_untouched(text):
    assert plain_preview(text) == text
    assert plain_preview(text, collapsed=True) == text
    assert plain_preview(text, collapsed=True, cut=True) == text


@pytest.mark.parametrize("text,plain", [
    ("**/etc/hosts** updated, **.env** missing, see **/var/log/app.log**.",
     "/etc/hosts updated, .env missing, see /var/log/app.log."),
    ("**/*.py, src/**/test_*.py, **/foo/** and **Done**", "**/*.py, src/**/test_*.py, **/foo/** and Done"),
])
def test_a_bold_path_loses_its_stars_and_a_glob_keeps_them(text, plain):
    assert plain_preview(text) == plain
    assert plain_preview(text, collapsed=True) == plain


AMOUNTS = [
    "- $500", "-$500", "- USD 500", "- US$5", "+ 15%", "+3.2%", ">95%", "> 100 orders", "> $250", "<5%", "< 5%", ">= 3",
    "<= 2.5", "- 5°C", "-5 °C", "± 2", "≥ 7", "~40", "- (5)", "-3e-5", "$5 - $10", "10-20", "5 > 3", "2 * 3 * 4", "2*3*4",
    "x**2", "1/2", "1_000", "٣٪", "- ٣", "2026-12-31", "31.12.2026", "09:10", "v1.2.3", "^1.2.3", "~1.2", "#412", "/var/log/5.gz",
    "C:\\_tmp\\5.log", r"^\[ERROR\]\s+.*$", r"\d+\.\d{2}", r"^[A-Z](\d+)$", r"\*5\_a\#", "arr[0]",
]


@pytest.mark.parametrize("around", [
    "{}", "Net change: {} today", "## Report\n\n{} today", "Update.\n{}\nDone", "- {}", "* {} seen", "> {}", "1. {}",
    "**Total:** {}, _fine_", "One.\n\n- one\n- {}\n- two", "Is it so? {}", "| A | B | C |\n|---|---|---|\n| x | {} | y |",
])
def test_every_number_keeps_its_sign_comparison_and_escapes(around):
    for amount in AMOUNTS:
        text = around.format(amount)
        assert amount in plain_preview(text), text
        for cut in (False, True):
            assert amount in plain_preview(" ".join(text.split()), collapsed=True, cut=cut), (text, cut)
    assert "- 5" in plain_preview(around.format("- `5`"))  # the sign outside its code span


def test_an_old_preview_cut_anywhere_shows_no_open_mark():
    """Every cut of the stored line: no bold, code or link mark, and no table divider, is left behind."""
    for end in range(4, len(STORED) + 1):
        shown = plain_preview(STORED[:end], collapsed=True, cut=True)
        assert not any(mark in shown for mark in ("**", "`", "](", "[", "http", "##", "--", "| |")), (end, shown)
        assert shown.startswith("Overnight summary"[:end - 3].strip()), (end, shown)


def test_a_card_directive_is_not_shown_as_text():
    assert plain_preview('Your chart:\n\n::preview{file="/home/me/chart.html"}\n\nAll good.') == 'Your chart: All good.'
    assert plain_preview('Your chart: ::preview{file="/home/me/ch', collapsed=True, cut=True) == 'Your chart:'
    assert plain_preview('Use std::vector{1} here') == 'Use std::vector{1} here'


@pytest.mark.parametrize("text, plain", [
    ("Todo:\n- [ ] 3 PRs\n- [x] 2 bugs", "Todo: 3 PRs. 2 bugs"),
    ("Merged:\n- [#412](https://e.com/412) search\n- [#7](https://e.com/7) docs", "Merged: #412 search. #7 docs"),
    ("> ## 2 open PRs", "2 open PRs"),
    ("![chart](data:image/png;base64," + "A" * 4000 + ")\n\nAll good", "chart. All good"),
    ("".join(f"- [file {n}](https://e.com/{'s' * 600}?sig={n})\n" for n in "abcdefg") + "\nDone",
     "file a. file b. file c. file d. file e. file f. file g. Done"),
    ("odd \x019\x01 bytes", "odd 9 bytes"),
])
def test_marks_before_a_number_and_long_addresses_leave_nothing_raw(text, plain):
    assert plain_preview(text) == plain
