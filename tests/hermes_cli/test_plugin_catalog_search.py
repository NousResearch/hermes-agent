"""Plugin catalog search (``plugin_catalog.filter_entries``) and ``hermes plugins search``.

Contracts:
- every query word must appear (in the name or title; as a whole word of a declared tool or the
  description), so ``token swap`` finds an entry naming both words apart and ``defi`` never "define"
- results rank exact name/title, name/title prefix, name/title contains, declared tool, description,
  keeping catalog order within a tier
- an empty query returns the catalog unchanged; the CLI lists a search best first and a browse by shelf
"""

from __future__ import annotations

import json

from hypothesis import given, strategies as st

from hermes_cli import plugin_catalog as pc
from hermes_cli import plugins_cmd_catalog

SHA = "38fe0fb53eff98d477f807432e965429e665ca33"


def _entry(name, description="", *, title="", tools=(), category="desktop"):
    entry = pc.entry_from_mapping({
        "name": name, "repo": f"https://github.com/example/{name}", "sha": SHA, "description": description,
        "maintainer": "example", "title": title, "category": category,
        "capabilities": {"provides_tools": list(tools)}}, name)
    assert entry is not None
    return entry


def _names(entries):
    return [e.name for e in entries]


def test_every_query_word_must_appear_but_not_as_one_phrase():
    entries = [
        _entry("dex-helper", "Quote a token, then swap it on any chain."),
        _entry("token-tracker", "Track token prices."),
        _entry("swap-bot", "Automates trades."),
    ]

    assert _names(pc.filter_entries(entries, "token swap")) == ["dex-helper"]
    assert _names(pc.filter_entries(entries, "swap token")) == ["dex-helper"]
    assert _names(pc.filter_entries(entries, "token-swap")) == ["dex-helper"]
    assert pc.filter_entries(entries, "token swap bridge") == []


def test_a_description_or_tool_word_matches_whole_words_only():
    entries = [
        _entry("abeyance", "Define custom workflows and their definitions."),
        _entry("offline-dict", "Looks words up.", tools=["dict_define", "lsp_definition"]),
        _entry("yield-scout", "Finds DeFi yields across chains."),
        _entry("helper", "Ships a defi-agent persona."),
        _entry("vault", "Holds funds.", tools=["defi_positions"]),
        _entry("lending", "Borrow against wallets."),
    ]

    assert _names(pc.filter_entries(entries, "defi")) == ["vault", "yield-scout", "helper"]
    assert _names(pc.filter_entries(entries, "wallet")) == ["lending"]


def test_name_and_title_matches_rank_above_tools_and_descriptions():
    entries = [
        _entry("alpha", "A wallet for agents."),
        _entry("bravo", "Signs things.", tools=["wallet_balance"]),
        _entry("my-wallet-tools", "Utilities."),
        _entry("wallet-connect", "Pairs dapps."),
        _entry("wallet", "The reference one."),
        _entry("zulu", "Spends funds.", title="Hermes Wallet by Example"),
    ]

    assert _names(pc.filter_entries(entries, "wallet")) == [
        "wallet",                          # exact name
        "wallet-connect",                  # name prefix
        "my-wallet-tools", "zulu",         # name or title contains, catalog order kept
        "bravo",                           # declared tool
        "alpha",                           # description only
    ]


def test_the_title_is_searched_and_an_exact_title_ranks_first():
    entries = [
        _entry("nvidia-drivers", "Installs NVIDIA drivers for the app."),
        _entry("geforce", "Game capture and driver updates.", title="NVIDIA App"),
    ]

    assert _names(pc.filter_entries(entries, "nvidia app")) == ["geforce", "nvidia-drivers"]
    assert _names(pc.filter_entries(entries, "App")) == ["geforce", "nvidia-drivers"]  # title, then description


def test_an_empty_query_returns_the_catalog_unchanged():
    entries = [_entry("zeta"), _entry("alpha"), _entry("mid")]

    for query in ("", "   ", "-_-"):
        assert pc.filter_entries(entries, query) is entries


_WORDS = ("wallet", "token", "swap", "defi", "agent", "chain")


@st.composite
def _catalog(draw) -> list[pc.PluginCatalogEntry]:
    count = draw(st.integers(min_value=0, max_value=8))
    phrase = st.lists(st.sampled_from(_WORDS), max_size=4).map(" ".join)
    return [_entry(f"p{i}-{draw(st.sampled_from(_WORDS))}", draw(phrase), title=draw(phrase),
                   tools=draw(st.lists(st.sampled_from(_WORDS), max_size=2)))
            for i in range(count)]


@given(entries=_catalog(), first=st.sampled_from(_WORDS), more=st.sampled_from(_WORDS))
def test_a_result_is_a_distinct_input_entry_and_another_word_only_narrows(entries, first, more):
    narrow = _names(pc.filter_entries(entries, f"{first} {more}"))
    broad = _names(pc.filter_entries(entries, first))

    assert len(set(broad)) == len(broad) and set(broad) <= set(_names(entries))
    assert set(narrow) <= set(broad)


def test_cli_search_lists_best_match_first_and_browse_keeps_the_shelf_order(monkeypatch, capsys):
    entries = [
        _entry("helper", "Can swap tokens.", category="automation"),
        _entry("swap-memory", "Remembers trades.", category="memory"),
        _entry("swap", "Exchanges tokens.", category="tools"),
    ]
    monkeypatch.setattr(plugins_cmd_catalog, "load_catalog_live", lambda: entries)
    monkeypatch.setenv("COLUMNS", "200")

    plugins_cmd_catalog.cmd_search("swap", json_output=True)
    assert [r["name"] for r in json.loads(capsys.readouterr().out)["results"]] == ["swap", "swap-memory", "helper"]

    def table_names(term):
        plugins_cmd_catalog.cmd_search(term)
        cells = [line.split("│")[1].strip() for line in capsys.readouterr().out.splitlines() if "│" in line]
        return [cell for cell in cells if cell in {"helper", "swap-memory", "swap"}]

    assert table_names("swap") == ["swap", "swap-memory", "helper"]
    assert table_names("") == ["helper", "swap-memory", "swap"]  # by shelf: automation, memory, tools
