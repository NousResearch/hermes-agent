"""Rotas e contratos atualizados de APIs cujo endpoint upstream foi aposentado."""

from __future__ import annotations

import json
import re
from dataclasses import replace

from _geo import IBGE_UF
from mcp_brasil.data.senado import client as senado_client
from mcp_brasil.data.tce_ce import client as tce_ce_client
from mcp_brasil.data.tcu import client as tcu_client
from mcp_brasil.data.siconfi import client as siconfi_client
from mcp_brasil.data.atlas_violencia import client as atlas_client
from mcp_brasil.data.atlas_violencia.schemas import (
    Fonte as AtlasFonte,
    Periodicidade as AtlasPeriodicidade,
    Serie as AtlasSerie,
    Tema as AtlasTema,
    Unidade as AtlasUnidade,
    ValorSerie as AtlasValorSerie,
)
from mcp_brasil.data.tce_es import client as tce_es_client
from mcp_brasil.datasets import anac_vra as anac_vra_dataset
from mcp_brasil.datasets.anac_vra import tools as anac_vra_tools

# ANAC's VRA directory publishes months 1–9 without a zero-padded month in
# the filename (for example VRA_20241.csv). Keep this compatibility override
# local until the upstream dataset spec is corrected.
_anac_vra_sources = tuple(
    (re.sub(r"VRA_(\d{4})0([1-9])\.csv", r"VRA_\1\2.csv", url), member, suffix)
    for url, member, suffix in anac_vra_dataset.DATASET_SPEC.sources
)

# CKAN retired the old TCE-ES obras resource. This active resource is the
# official engineering-works procurement dataset verified through package_search.
_TCE_ES_OBRAS_RESOURCE = "5996670d-819d-47a6-8496-0c999f4639eb"

async def _tce_es_buscar_obras(*, q=None, situacao=None, limit=20, offset=0):
    params = {"resource_id": _TCE_ES_OBRAS_RESOURCE, "limit": limit, "offset": offset}
    if q:
        params["q"] = q
    if situacao:
        params["filters"] = json.dumps({"SituacaoObra": situacao})
    raw = await tce_es_client.http_get(tce_es_client.CKAN_BASE, params=params)
    records, total = tce_es_client._parse_ckan(raw)
    obras = []
    for row in records:
        numero_edital = row.get("NumeroEdital")
        ano_edital = row.get("AnoEdital")
        numero_contrato = row.get("NumeroInstrumentoContratacao")
        ano_contrato = row.get("AnoInstrumentoContratacao")
        obras.append(tce_es_client.Obra(
            Licitacao=f"{numero_edital}/{ano_edital}" if numero_edital and ano_edital else row.get("IdentificacaoContratacao"),
            Contrato=f"{numero_contrato}/{ano_contrato}" if numero_contrato and ano_contrato else row.get("IdentificacaoInstrumentoContratacao"),
            DataAssinaturaContrato=row.get("DataAssinaturaInstrumentoContratacao"),
            Empresa=row.get("NomeContratado"),
            EmpresaCNPJ=row.get("NumeroIdentificacaoContratado1") if row.get("TipoIdentificacaoContratado1") == "2" else None,
            Situacao=row.get("SituacaoObra"),
        ))
    return obras, total

async def _atlas_cms_catalog(path: str) -> list[dict]:
    """Read paginated catalogs from IPEA's current CMS API and normalize its envelope."""
    rows: list[dict] = []
    page = 1
    while True:
        payload = await atlas_client.http_get(
            f"https://www.ipea.gov.br/cms/api/{path}",
            params={"pagination[page]": page, "pagination[pageSize]": 100},
        )
        batch = payload.get("data", []) if isinstance(payload, dict) else payload
        if not isinstance(batch, list) or not batch:
            return rows
        rows.extend(item for item in batch if isinstance(item, dict))
        pagination = payload.get("meta", {}).get("pagination", {}) if isinstance(payload, dict) else {}
        if page >= pagination.get("pageCount", page):
            return rows
        page += 1

async def _atlas_listar_temas() -> list[AtlasTema]:
    rows = await _atlas_cms_catalog("temas")
    return [AtlasTema(id=row["id"], titulo=row.get("titulo") or row.get("tema"),
                      tema_id=row.get("tema_id") or 0, tipo=row.get("tipo") or 0)
            for row in rows if isinstance(row, dict) and (row.get("titulo") or row.get("tema"))]

async def _atlas_listar_fontes() -> list[AtlasFonte]:
    rows = await _atlas_cms_catalog("fontes")
    return [AtlasFonte(id=row["id"], titulo=row.get("titulo") or row.get("nome"))
            for row in rows if isinstance(row, dict) and (row.get("titulo") or row.get("nome"))]

async def _atlas_listar_unidades() -> list[AtlasUnidade]:
    rows = await _atlas_cms_catalog("unidades")
    return [AtlasUnidade(id=row["id"], titulo=row["Titulo"])
            for row in rows if isinstance(row, dict) and row.get("Titulo")]

async def _atlas_listar_periodicidades() -> list[AtlasPeriodicidade]:
    rows = await _atlas_cms_catalog("periodicidades")
    return [AtlasPeriodicidade(id=row["id"], titulo=row["Titulo"])
            for row in rows if isinstance(row, dict) and row.get("Titulo")]

async def _atlas_consultar_tema(tema_id: int):
    return next((tema for tema in await _atlas_listar_temas() if tema.id == tema_id), None)

def _atlas_serie(row: dict) -> AtlasSerie:
    return AtlasSerie(id=row["id"], titulo=row["Titulo"])

async def _atlas_listar_series(tema_id: int) -> list[AtlasSerie]:
    return [_atlas_serie(row) for row in await _atlas_cms_catalog("series")
            if row.get("tema_id") == tema_id and row.get("Titulo")]

async def _atlas_consultar_serie(serie_id: int):
    row = next((item for item in await _atlas_cms_catalog("series") if item.get("id") == serie_id), None)
    return _atlas_serie(row) if row else None

_ATLAS_VALUES_URL = "https://www.ipea.gov.br/dados-api/series-values"

_ATLAS_REGION_NAMES = {1: "Norte", 2: "Nordeste", 3: "Sudeste", 4: "Sul", 5: "Centro-Oeste"}


_ATLAS_UF_NAMES = IBGE_UF

async def _atlas_values(serie_id: int, abrangencia: int) -> list[AtlasValorSerie]:
    """Map IPEA's current data API response into the existing tool contract."""
    payload = await atlas_client.http_get(f"{_ATLAS_VALUES_URL}/{serie_id}/{abrangencia}")
    if not isinstance(payload, list):
        return []
    values = payload
    if abrangencia == 1:
        values = [row for row in values if row.get("regiao_id") == 1076]
    mapped = []
    for row in values:
        region_id = row.get("regiao_id")
        if region_id is None:
            continue
        if abrangencia == 1:
            label = "Brasil"
        elif abrangencia == 2:
            label = _ATLAS_REGION_NAMES.get(region_id, f"Região {region_id}")
        elif abrangencia == 3:
            label = _ATLAS_UF_NAMES.get(region_id, f"UF {region_id}")
        else:
            label = f"Município {region_id}"
        periodo = row.get("periodo")
        mapped.append(AtlasValorSerie(
            cod=str(region_id), sigla=label,
            valor=None if row.get("valor") is None else str(row["valor"]),
            periodo=str(periodo)[:4] if periodo else None,
        ))
    return mapped

async def _atlas_consultar_valores(serie_id: int, abrangencia: int) -> list[AtlasValorSerie]:
    return await _atlas_values(serie_id, abrangencia)

async def _atlas_consultar_valores_por_regioes(
    serie_id: int, abrangencia: int, regioes: str,
) -> list[AtlasValorSerie]:
    requested = {item.strip() for item in regioes.split(",") if item.strip()}
    region_aliases = {
        code[:-1]: code for code in requested
        if abrangencia == 4 and len(code) == 7 and code.isdigit()
    }
    normalized = {
        code[:-1] if abrangencia == 4 and len(code) == 7 and code.isdigit() else code
        for code in requested
    }
    values = [value for value in await _atlas_values(serie_id, abrangencia) if value.cod in normalized]
    return [
        value.model_copy(update={"cod": region_aliases[value.cod], "sigla": f"Município IBGE {region_aliases[value.cod]}"})
        if abrangencia == 4 and value.cod in region_aliases else value
        for value in values
    ]

async def _tce_ce_listar_municipios_compat():
    """Normalize the current TCE-CE open-data response for the upstream schema."""
    raw = await tce_ce_client.http_get(tce_ce_client.MUNICIPIOS_URL)
    items = raw.get("elements", raw.get("data", [])) if isinstance(raw, dict) else []
    if isinstance(items, dict):
        items = items.get("elements", items.get("data", []))
    from mcp_brasil.data.tce_ce.schemas import Municipio

    return [
        Municipio(
            codigo_municipio=str(item.get("codigo_municipio") or item.get("codigo_municipio_ibge") or ""),
            nome_municipio=item.get("nome_municipio"),
        )
        for item in items
        if isinstance(item, dict)
    ]

_tcu_http_get = tcu_client.http_get

async def _tcu_http_get_compat(url: str, *args, **kwargs):
    """Apply the TCU contract schema's declared defaults to null upstream fields."""
    payload = await _tcu_http_get(url, *args, **kwargs)
    if url != tcu_client.TERMOS_CONTRATUAIS_URL or not isinstance(payload, list):
        return payload
    fields = tcu_client.TermoContratual.model_fields
    normalized = []
    for record in payload:
        if not isinstance(record, dict):
            normalized.append(record)
            continue
        item = dict(record)
        for name, field in fields.items():
            source_name = field.alias or name
            if source_name in item and item[source_name] is None and field.default is not None:
                item[source_name] = field.default
        normalized.append(item)
    return normalized


def install(mcp) -> None:
    anac_vra_dataset.DATASET_SPEC = replace(
        anac_vra_dataset.DATASET_SPEC,
        url=_anac_vra_sources[-1][0],
        sources=_anac_vra_sources,
        source_encoding="utf-8",
    )

    anac_vra_tools.DATASET_SPEC = anac_vra_dataset.DATASET_SPEC

    # The upstream endpoints below were retired. These replacement routes and
    # response envelopes are documented by the agencies and verified at startup.
    senado_client.LEGISLATURA_URL = (
        "https://legis.senado.leg.br/dadosabertos/plenario/lista/legislaturas.json"
    )

    tce_ce_client.MUNICIPIOS_URL = "https://api-dados-abertos.tce.ce.gov.br/sim/municipios"

    siconfi_client.SICONFI_API_BASE = "https://apidatalake.tesouro.gov.br/ords/cdwhprd/siconfi/tt"

    tce_es_client.buscar_obras = _tce_es_buscar_obras

    atlas_client.listar_temas = _atlas_listar_temas

    atlas_client.listar_fontes = _atlas_listar_fontes

    atlas_client.listar_unidades = _atlas_listar_unidades

    atlas_client.listar_periodicidades = _atlas_listar_periodicidades

    atlas_client.consultar_tema = _atlas_consultar_tema

    atlas_client.listar_series = _atlas_listar_series

    atlas_client.consultar_serie = _atlas_consultar_serie

    atlas_client.consultar_valores = _atlas_consultar_valores

    atlas_client.consultar_valores_por_regioes = _atlas_consultar_valores_por_regioes

    tce_ce_client.listar_municipios = _tce_ce_listar_municipios_compat

    tcu_client.http_get = _tcu_http_get_compat
