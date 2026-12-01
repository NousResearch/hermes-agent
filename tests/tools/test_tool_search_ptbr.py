"""tool_search over Portuguese catalogs (MCP Brasil): accents, plurals, stopwords, and the
domain summary a collapsed server keeps in the listing."""

from __future__ import annotations

import json
from typing import Any


def _td(name: str, description: str, properties: dict[str, Any] | None = None,
        required: list[str] | None = None) -> dict[str, Any]:
    params: dict[str, Any] = {"type": "object", "properties": properties or {}}
    if required is not None:
        params["required"] = required
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": params}}


_PT_CATALOG = [
    _td("mcp__mcp_brasil__saude_buscar_estabelecimentos",
        "Busca estabelecimentos de saúde no CNES por município."),
    _td("mcp__mcp_brasil__transparencia_buscar_licitacoes",
        "Consulta licitações do Portal da Transparência por órgão e período."),
    _td("mcp__mcp_brasil__camara_despesas_deputado",
        "Despesas da cota parlamentar de um deputado federal."),
    _td("mcp__mcp_brasil__inpe_previsao_tempo", "Previsão do tempo por cidade."),
    _td("mcp__mcp_brasil__bcb_cotacao_cambio", "Cotação de câmbio do dólar e outras moedas."),
]


def _names(query: str) -> list[str]:
    from tools.tool_search_catalog import build_catalog, search_catalog

    return [e.name for e in search_catalog(build_catalog(_PT_CATALOG), query, limit=3)]


def test_query_without_accents_matches_accented_description():
    """An ASCII tokenizer split "dólar" into "d" + "lar" and "município" into "munic" + "pio":
    an unaccented query word never met them, became the rarest-token gate, and the query
    returned nothing."""
    assert _names("dolar")[:1] == ["mcp__mcp_brasil__bcb_cotacao_cambio"]
    assert _names("municipio saude")[:1] == ["mcp__mcp_brasil__saude_buscar_estabelecimentos"]


def test_accented_query_still_matches():
    assert _names("saúde estabelecimentos")[:1] == ["mcp__mcp_brasil__saude_buscar_estabelecimentos"]
    assert _names("licitação")[:1] == ["mcp__mcp_brasil__transparencia_buscar_licitacoes"]


def test_portuguese_plurals_meet_their_singular():
    assert _names("previsoes do tempo")[:1] == ["mcp__mcp_brasil__inpe_previsao_tempo"]
    assert _names("despesas dos deputados")[:1] == ["mcp__mcp_brasil__camara_despesas_deputado"]


def test_english_queries_still_stem():
    from tools.tool_search_catalog import build_catalog, search_catalog

    catalog = build_catalog([_td("mcp__gh__create_issue", "Create a new issue in a repository.")])
    assert [e.name for e in search_catalog(catalog, "create issues", limit=3)] == ["mcp__gh__create_issue"]


def _register(toolset: str, defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from tools.registry import registry

    for td in defs:
        fn = td["function"]
        registry.register(name=fn["name"], handler=lambda args, **kwargs: "{}", schema=fn,
                          toolset=toolset)
    return defs


def test_collapsed_server_lists_its_domains():
    """A server too big to list keeps one line naming its tool-name domains with counts."""
    from tools.tool_search_catalog import build_catalog_listing_with_form

    defs = _register("mcp-ptdomains", [
        _td(f"mcp__ptdomains__{domain}_consulta_{i:03d}", "Consulta dados públicos.")
        for domain, count in (("camara", 30), ("senado", 20), ("saude", 10))
        for i in range(count)])

    text, form = build_catalog_listing_with_form(defs, max_tokens=300)

    assert form == "groups"
    assert "ptdomains (60 tools — names not listed" in text
    assert "Domains: camara (30), saude (10), senado (20)" in text


def test_validation_error_echoes_only_the_failing_property():
    """A failed tool_call returns the schema slice to fix, not every property again."""
    from tools.tool_search import validate_deferred_call_args

    properties = {"uf": {"type": "string"}, "ano": {"type": "integer"},
                  **{f"filtro_{i}": {"type": "string", "description": "x" * 200} for i in range(10)}}
    _register("mcp-ptvalid", [_td("mcp__ptvalid__ibge_consulta", "IBGE", properties, ["uf"])])

    missing = json.loads(validate_deferred_call_args("mcp__ptvalid__ibge_consulta", {}))
    assert missing["parameters"] == {"type": "object", "properties": {"uf": {"type": "string"}},
                                     "required": ["uf"]}

    wrong_type = json.loads(validate_deferred_call_args("mcp__ptvalid__ibge_consulta",
                                                        {"uf": "MG", "ano": "dois mil"}))
    assert set(wrong_type["parameters"]["properties"]) == {"ano"}
    assert wrong_type["parameters"]["required"] == ["uf"]


def test_server_search_aliases_reach_tools_by_prefix(monkeypatch):
    """``mcp_servers.<server>.search_aliases`` indexes extra words for every tool whose own
    name starts with the prefix, so "gasolina" finds the ANP tool whose text never says it."""
    import hermes_cli.config
    from tools.tool_search_catalog import build_catalog, search_catalog

    defs = _register("mcp-ptalias", [
        _td("mcp__ptalias__anp_precos_revenda", "Série histórica de preços de revenda."),
        _td("mcp__ptalias__ana_buscar_estacoes", "Busca estações por código ou rio."),
    ])
    monkeypatch.setattr(hermes_cli.config, "load_config_readonly", lambda: {"mcp_servers": {
        "ptalias": {"search_aliases": {"anp": "petróleo gasolina diesel combustíveis",
                                       "ana": "água chuva vazão"}}}})

    catalog = build_catalog(defs)

    assert [e.name for e in search_catalog(catalog, "preço da gasolina", limit=3)] == [
        "mcp__ptalias__anp_precos_revenda"]
    assert [e.name for e in search_catalog(catalog, "vazão do rio", limit=3)] == [
        "mcp__ptalias__ana_buscar_estacoes"]
    # Index-only: the model-facing description is unchanged.
    assert catalog[0].description == "Série histórica de preços de revenda."
