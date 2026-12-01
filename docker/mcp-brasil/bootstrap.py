"""Apply local compatibility and output adapters before starting MCP Brasil."""

from __future__ import annotations

import json
import html
import re
import asyncio
import os
import csv
import io
import shutil
import tempfile
import time
import unicodedata
import zipfile
from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

from fastmcp import Context
from mcp_brasil.server import mcp
from mcp_brasil.data.camara import client as camara_client
from mcp_brasil.data.camara import tools as camara_tools
from mcp_brasil.data.senado import client as senado_client
from mcp_brasil.data.senado import tools as senado_tools
from mcp_brasil.data.senado.constants import SENADO_API_BASE
from mcp_brasil.data.jurisprudencia import client as jurisprudencia_client
from mcp_brasil.data.jurisprudencia import tools as jurisprudencia_tools
from mcp_brasil.data.jurisprudencia.constants import (
    STF_API_BASE,
    STF_SEARCH_PARAMS,
    STJ_API_BASE,
    STJ_SEARCH_PARAMS,
)
from mcp_brasil.data.senado.schemas import MateriaResumo
from mcp_brasil.data.tce_ce import client as tce_ce_client
from mcp_brasil.data.tcu import client as tcu_client
from mcp_brasil.data.siconfi import client as siconfi_client
from mcp_brasil.data.atlas_violencia import client as atlas_client
from mcp_brasil.data.b3 import client as b3_client
from mcp_brasil.data.b3 import tools as b3_tools
from mcp_brasil.data.atlas_violencia.schemas import (
    Fonte as AtlasFonte,
    Periodicidade as AtlasPeriodicidade,
    Serie as AtlasSerie,
    Tema as AtlasTema,
    Unidade as AtlasUnidade,
    ValorSerie as AtlasValorSerie,
)
from mcp_brasil.data.tce_es import client as tce_es_client
from mcp_brasil.data.ibge import client as ibge_client
from mcp_brasil.data.ibge import tools as ibge_tools
from mcp_brasil.data.tse import client as tse_client, tools as tse_tools
from mcp_brasil.data.tse.constants import CARGO_CODES_CDN, ELEICOES_CDN, RESULTADOS_CDN_BASE, UFS_BRASIL
from mcp_brasil.data.bps import client as bps_client, tools as bps_tools
from mcp_brasil.data.bps.constants import BPS_URL
from mcp_brasil.data.transparencia import client as transparencia_client
from mcp_brasil.data.transparencia import tools as transparencia_tools
from mcp_brasil.data.saude import client as saude_client, tools as saude_tools
from mcp_brasil.data.saude import constants as saude_constants
from mcp_brasil.data.compras.dadosabertos import client as catmat_client
from mcp_brasil.data.opendatasus import tools as opendatasus_tools
from mcp_brasil.data.imunizacao import tools as imunizacao_tools
from mcp_brasil._shared.http_client import http_get, http_post
from mcp_brasil.datasets import anac_vra as anac_vra_dataset
from mcp_brasil.datasets.anac_vra import tools as anac_vra_tools
from anvisa_hermes_adapter import register_anvisa_tools
from inpe_hermes_adapter import register_inpe_tools
from pf_prf_hermes_adapter import patch_dados_gov_br, register_pf_prf_tools
from defesa_civil_hermes_adapter import register_defesa_civil_tools


# The pinned upstream MCP Brasil client currently sends parameter names that
# differ from the Portal da Transparência OpenAPI for aggregated expenses and
# servants. Keep this compatibility layer local until the upstream mappings
# are corrected; the wrappers below expose only filters the official routes
# accept and require the documented minimum filters in the MCP schema.
async def _transparencia_consultar_despesas_orgao(
    codigo_orgao: str,
    ano: int,
    pagina: int = 1,
):
    params = {"ano": ano, "orgao": codigo_orgao, "pagina": pagina}
    data = await transparencia_client._get(
        transparencia_client.DESPESAS_ORGAO_URL, params
    )
    return transparencia_client._safe_parse_list(
        data, transparencia_client._parse_despesa_orgao, "despesas-orgao"
    )


async def _transparencia_consultar_despesas_funcional(
    ano: int,
    codigo_funcao: str,
    codigo_orgao: str | None = None,
    pagina: int = 1,
):
    params = {"ano": ano, "funcao": codigo_funcao, "pagina": pagina}
    data = await transparencia_client._get(
        transparencia_client.DESPESAS_FUNCIONAL_URL, params
    )
    return transparencia_client._safe_parse_list(
        data, transparencia_client._parse_despesa_funcional, "despesas-funcional"
    )


async def _transparencia_buscar_servidores_por_orgao(
    codigo_orgao: str,
    pagina: int = 1,
):
    params = {"orgaoLotacao": codigo_orgao, "pagina": pagina}
    data = await transparencia_client._get(
        transparencia_client.SERVIDORES_POR_ORGAO_URL, params
    )
    return transparencia_client._safe_parse_list(
        data, transparencia_client._parse_servidor_agregado, "servidores-por-orgao"
    )


async def _transparencia_buscar_remuneracoes_servidores(
    mes_ano: int,
    cpf: str | None = None,
    id_servidor: int | None = None,
    pagina: int = 1,
):
    if not cpf and not id_servidor:
        raise ValueError("Informe cpf ou id_servidor, além do mês/ano (AAAAMM).")
    params = {"mesAno": mes_ano, "pagina": pagina}
    if cpf:
        params["cpf"] = transparencia_client._clean_cpf_cnpj(cpf)
    if id_servidor:
        params["id"] = id_servidor
    data = await transparencia_client._get(
        transparencia_client.SERVIDORES_REMUNERACAO_URL, params
    )
    return transparencia_client._safe_parse_list(
        data, transparencia_client._parse_remuneracao, "remuneracoes"
    )


async def _transparencia_buscar_documentos_despesa(
    fase: int,
    data_emissao: str | None = None,
    codigo_favorecido: str | None = None,
    ano: int | None = None,
    unidade_gestora: str | None = None,
    gestao: str | None = None,
    pagina: int = 1,
):
    params = {"fase": fase, "pagina": pagina}
    if codigo_favorecido:
        if ano is None:
            raise ValueError("Informe o ano junto com o código do favorecido.")
        params.update({
            "codigoPessoa": transparencia_client._clean_cpf_cnpj(codigo_favorecido),
            "ano": ano,
        })
        if unidade_gestora:
            params["ug"] = unidade_gestora
        if gestao:
            params["gestao"] = gestao
        url = transparencia_client.DESPESAS_DOCUMENTOS_FAVORECIDO_URL
    else:
        if not data_emissao:
            raise ValueError("Informe data_emissao em DD/MM/AAAA ou codigo_favorecido com ano.")
        params["dataEmissao"] = data_emissao
        if unidade_gestora:
            params["unidadeGestora"] = unidade_gestora
        if gestao:
            params["gestao"] = gestao
        url = transparencia_client.DESPESAS_DOCUMENTOS_URL
    data = await transparencia_client._get(url, params)
    return transparencia_client._safe_parse_list(
        data, transparencia_client._parse_documento_despesa, "documentos-despesa"
    )


def _transparencia_parse_brl(value):
    if value is None or isinstance(value, (int, float)):
        return value
    normalized = str(value).strip().replace(".", "").replace(",", ".")
    try:
        return float(normalized)
    except ValueError:
        return None


_transparencia_original_parse_despesa_orgao = transparencia_client._parse_despesa_orgao
_transparencia_original_parse_despesa_funcional = transparencia_client._parse_despesa_funcional
_transparencia_original_parse_servidor_agregado = transparencia_client._parse_servidor_agregado
_transparencia_original_parse_funcao_cargo = transparencia_client._parse_funcao_cargo
_transparencia_original_parse_recurso = transparencia_client._parse_recurso
_transparencia_original_parse_servidor = transparencia_client._parse_servidor


def _transparencia_parse_despesa_orgao(raw):
    normalized = {
        **raw,
        "orgao": {"codigo": raw.get("codigoOrgao"), "nome": raw.get("orgao")},
        "valorEmpenhado": _transparencia_parse_brl(raw.get("empenhado")),
        "valorLiquidado": _transparencia_parse_brl(raw.get("liquidado")),
        "valorPago": _transparencia_parse_brl(raw.get("pago")),
    }
    return _transparencia_original_parse_despesa_orgao(normalized)


def _transparencia_parse_despesa_funcional(raw):
    normalized = {
        **raw,
        "funcao": {"descricao": raw.get("funcao")},
        "subfuncao": {"descricao": raw.get("subfuncao")},
        "programa": {"descricao": raw.get("programa")},
        "acao": {"descricao": raw.get("acao")},
        "valorEmpenhado": _transparencia_parse_brl(raw.get("empenhado")),
        "valorLiquidado": _transparencia_parse_brl(raw.get("liquidado")),
        "valorPago": _transparencia_parse_brl(raw.get("pago")),
    }
    return _transparencia_original_parse_despesa_funcional(normalized)


def _transparencia_parse_servidor_agregado(raw):
    orgao_codigo = raw.get("codOrgaoExercicioSiape") or raw.get("codOrgaoLotacaoSiape")
    orgao_nome = raw.get("nomOrgaoExercicioSiape") or raw.get("nomOrgaoLotacaoSiape")
    normalized = {
        **raw,
        "orgao": {"codigo": orgao_codigo, "nome": orgao_nome},
        "quantidade": raw.get("qntPessoas") or raw.get("qntVinculos"),
    }
    return _transparencia_original_parse_servidor_agregado(normalized)


def _transparencia_parse_funcao_cargo(raw):
    normalized = {
        **raw,
        "nome": raw.get("descricaoFuncaoCargo") or raw.get("nome"),
        "tipo": raw.get("codigoFuncaoCargo") or raw.get("tipo"),
    }
    return _transparencia_original_parse_funcao_cargo(normalized)


def _transparencia_parse_recurso(raw):
    ano_mes = str(raw.get("anoMes") or "")
    ano = int(ano_mes[:4]) if len(ano_mes) == 6 and ano_mes.isdigit() else raw.get("ano")
    mes = int(ano_mes[4:]) if len(ano_mes) == 6 and ano_mes.isdigit() else raw.get("mes")
    normalized = {
        **raw,
        "ano": ano,
        "mes": mes,
        "nomeFavorecido": raw.get("nomePessoa") or raw.get("nomeFavorecido"),
        "nomeOrgao": raw.get("nomeOrgao") or raw.get("nomeOrgaoSuperior"),
        "uf": raw.get("siglaUFPessoa") or raw.get("uf"),
    }
    return _transparencia_original_parse_recurso(normalized)


def _transparencia_parse_servidor(raw):
    servidor = raw.get("servidor") or raw
    pessoa = servidor.get("pessoa") or {}
    normalized = {
        **servidor,
        "cpf": pessoa.get("cpfFormatado") or pessoa.get("cpf"),
        "nome": pessoa.get("nome"),
        "situacao": servidor.get("situacao"),
    }
    return _transparencia_original_parse_servidor(normalized)


transparencia_client._parse_despesa_orgao = _transparencia_parse_despesa_orgao
transparencia_client._parse_despesa_funcional = _transparencia_parse_despesa_funcional
transparencia_client._parse_servidor_agregado = _transparencia_parse_servidor_agregado
transparencia_client._parse_funcao_cargo = _transparencia_parse_funcao_cargo
transparencia_client._parse_recurso = _transparencia_parse_recurso
transparencia_client._parse_servidor = _transparencia_parse_servidor
transparencia_client.consultar_despesas_orgao = _transparencia_consultar_despesas_orgao
transparencia_client.consultar_despesas_funcional = _transparencia_consultar_despesas_funcional
transparencia_client.buscar_servidores_por_orgao = _transparencia_buscar_servidores_por_orgao
transparencia_client.buscar_remuneracoes_servidores = _transparencia_buscar_remuneracoes_servidores
transparencia_client.buscar_documentos_despesa = _transparencia_buscar_documentos_despesa

transparencia_provider = next(
    provider for provider in mcp.providers
    if any(getattr(transform, "_prefix", None) == "transparencia" for transform in provider._transforms)
)
transparencia_server = transparencia_provider._inner.server
transparencia_server.remove_tool("consultar_despesas_orgao")
transparencia_server.remove_tool("consultar_despesas_funcional")
transparencia_server.remove_tool("buscar_remuneracoes_servidores")
transparencia_server.remove_tool("buscar_documentos_despesa")


@transparencia_server.tool(name="consultar_despesas_orgao")
async def _tool_consultar_despesas_orgao(
    codigo_orgao: str,
    ano: int,
    pagina: int = 1,
) -> str:
    """Consulta execução anual de despesas de um órgão federal.

    Args:
        codigo_orgao: Código SIAFI do órgão.
        ano: Ano de referência obrigatório.
        pagina: Página de resultados.
    """
    despesas = await transparencia_client.consultar_despesas_orgao(
        codigo_orgao=codigo_orgao, ano=ano, pagina=pagina
    )
    if not despesas:
        return f"Nenhuma despesa encontrada para o órgão '{codigo_orgao}' em {ano}."
    rows = [
        (
            item.orgao_codigo or "—",
            (item.orgao_nome or "—")[:40],
            transparencia_tools.format_brl(item.empenhado) if item.empenhado is not None else "—",
            transparencia_tools.format_brl(item.liquidado) if item.liquidado is not None else "—",
            transparencia_tools.format_brl(item.pago) if item.pago is not None else "—",
        )
        for item in despesas
    ]
    table = f"Despesas do órgão {codigo_orgao} em {ano} (página {pagina}):\n\n"
    return table + transparencia_tools.markdown_table(
        ["Código", "Órgão", "Empenhado", "Liquidado", "Pago"], rows
    ) + transparencia_tools._pagination_hint(len(despesas), pagina)


@transparencia_server.tool(name="consultar_despesas_funcional")
async def _tool_consultar_despesas_funcional(
    ano: int,
    codigo_funcao: str,
    pagina: int = 1,
) -> str:
    """Consulta despesas por função orçamentária no ano informado.

    Args:
        ano: Ano de referência.
        codigo_funcao: Código da função orçamentária (por exemplo, 10 para Saúde).
        pagina: Página de resultados.
    """
    despesas = await transparencia_client.consultar_despesas_funcional(
        ano=ano, codigo_funcao=codigo_funcao, pagina=pagina
    )
    if not despesas:
        return f"Nenhuma despesa funcional-programática encontrada para a função {codigo_funcao} em {ano}."
    rows = [
        (
            item.funcao or "—",
            (item.programa or "—")[:30],
            (item.acao or "—")[:30],
            transparencia_tools.format_brl(item.empenhado) if item.empenhado is not None else "—",
            transparencia_tools.format_brl(item.pago) if item.pago is not None else "—",
        )
        for item in despesas
    ]
    table = f"Despesas funcionais ({ano}, página {pagina}):\n\n"
    return table + transparencia_tools.markdown_table(
        ["Função", "Programa", "Ação", "Empenhado", "Pago"], rows
    ) + transparencia_tools._pagination_hint(len(despesas), pagina)


@transparencia_server.tool(name="buscar_remuneracoes_servidores")
async def _tool_buscar_remuneracoes_servidores(
    mes_ano: int,
    cpf: str | None = None,
    id_servidor: int | None = None,
    pagina: int = 1,
) -> str:
    """Consulta remuneração pública pelo CPF ou ID do servidor e mês AAAAMM.

    Args:
        mes_ano: Mês de referência no formato AAAAMM.
        cpf: CPF do servidor, quando essa forma de consulta for apropriada.
        id_servidor: ID público do servidor no Portal da Transparência.
        pagina: Página de resultados.
    """
    if not cpf and not id_servidor:
        return "Informe cpf ou id_servidor e o mês de referência no formato AAAAMM."
    remuneracoes = await transparencia_client.buscar_remuneracoes_servidores(
        cpf=cpf, id_servidor=id_servidor, mes_ano=mes_ano, pagina=pagina
    )
    if not remuneracoes:
        return "Nenhuma remuneração encontrada para os parâmetros informados."
    rows = [
        (
            (item.nome or "—")[:40],
            (item.orgao or "—")[:30],
            transparencia_tools.format_brl(item.remuneracao_basica)
            if item.remuneracao_basica is not None else "—",
            transparencia_tools.format_brl(item.remuneracao_apos_deducoes)
            if item.remuneracao_apos_deducoes is not None else "—",
        )
        for item in remuneracoes
    ]
    header = f"Remuneração de servidor ({mes_ano}, página {pagina}):\n\n"
    return header + transparencia_tools.markdown_table(
        ["Servidor", "Órgão", "Bruta", "Após deduções"], rows
    ) + transparencia_tools._pagination_hint(len(remuneracoes), pagina)


@transparencia_server.tool(name="buscar_documentos_despesa")
async def _tool_buscar_documentos_despesa(
    fase: int,
    data_emissao: str | None = None,
    codigo_favorecido: str | None = None,
    ano: int | None = None,
    unidade_gestora: str | None = None,
    gestao: str | None = None,
    pagina: int = 1,
) -> str:
    """Busca documentos de despesa por data ou favorecido.

    Use fase 1 para empenho, 2 para liquidação e 3 para pagamento. Para a
    busca geral, informe data_emissao em DD/MM/AAAA. Para restringir a um
    favorecido, informe codigo_favorecido e ano.
    """
    if codigo_favorecido and ano is None:
        return "Para buscar por favorecido, informe também o ano."
    if not codigo_favorecido and not data_emissao:
        return "Informe data_emissao em DD/MM/AAAA ou codigo_favorecido com ano."
    docs = await transparencia_client.buscar_documentos_despesa(
        fase=fase,
        data_emissao=data_emissao,
        codigo_favorecido=codigo_favorecido,
        ano=ano,
        unidade_gestora=unidade_gestora,
        gestao=gestao,
        pagina=pagina,
    )
    if not docs:
        return "Nenhum documento de despesa encontrado para os filtros informados."
    rows = [
        (
            item.codigo or "—",
            item.tipo or "—",
            item.data or "—",
            transparencia_tools.format_brl(item.valor) if item.valor is not None else "—",
            (item.favorecido or "—")[:30],
            (item.orgao or "—")[:25],
        )
        for item in docs
    ]
    return f"Documentos de despesa (página {pagina}):\n\n" + transparencia_tools.markdown_table(
        ["Código", "Tipo", "Data", "Valor", "Favorecido", "Órgão"], rows
    ) + transparencia_tools._pagination_hint(len(docs), pagina)


# ANAC's VRA directory publishes months 1–9 without a zero-padded month in
# the filename (for example VRA_20241.csv). Keep this compatibility override
# local until the upstream dataset spec is corrected.
_anac_vra_sources = tuple(
    (re.sub(r"VRA_(\d{4})0([1-9])\.csv", r"VRA_\1\2.csv", url), member, suffix)
    for url, member, suffix in anac_vra_dataset.DATASET_SPEC.sources
)
anac_vra_dataset.DATASET_SPEC = replace(
    anac_vra_dataset.DATASET_SPEC,
    url=_anac_vra_sources[-1][0],
    sources=_anac_vra_sources,
    source_encoding="utf-8",
)
anac_vra_tools.DATASET_SPEC = anac_vra_dataset.DATASET_SPEC


# CNES documents codigo_municipio as the six-digit CNES code. Chat users often
# provide the seven-digit IBGE code; normalize only that well-defined form.
_saude_original_parser = saude_client._parse_estabelecimento


def _saude_parse_estabelecimento(raw):
    item = _saude_original_parser(raw)
    municipio = item.codigo_municipio
    if municipio and municipio.isdigit() and len(municipio) == 7:
        item.codigo_municipio = municipio[:6]
    # descricao_turno_atendimento is service hours, not the unit type.
    item.descricao_tipo = f"Tipo CNES {item.codigo_tipo}" if item.codigo_tipo else None
    return item


saude_client._parse_estabelecimento = _saude_parse_estabelecimento
saude_client._saude_original_buscar = saude_client.buscar_estabelecimentos
saude_client._saude_original_buscar_tipo = saude_client.buscar_estabelecimentos_por_tipo
_cnes_type_labels = None


async def _cnes_apply_type_labels(units):
    global _cnes_type_labels
    if _cnes_type_labels is None:
        try:
            _cnes_type_labels = {item.codigo: item.descricao for item in await saude_client.listar_tipos_estabelecimento()}
        except Exception:
            _cnes_type_labels = {}
    for unit in units:
        unit.descricao_tipo = _cnes_type_labels.get(unit.codigo_tipo) or (f"Tipo CNES {unit.codigo_tipo}" if unit.codigo_tipo else None)
    return units


def _cnes_municipio(value):
    if value and value.isdigit() and len(value) == 7:
        return value[:6]
    return value


async def _saude_buscar_estabelecimentos(**kwargs):
    kwargs["codigo_municipio"] = _cnes_municipio(kwargs.get("codigo_municipio"))
    return await _cnes_apply_type_labels(await saude_client._saude_original_buscar(**kwargs))


async def _saude_buscar_por_tipo(**kwargs):
    kwargs["codigo_municipio"] = _cnes_municipio(kwargs.get("codigo_municipio"))
    return await _cnes_apply_type_labels(await saude_client._saude_original_buscar_tipo(**kwargs))


saude_client.buscar_estabelecimentos = _saude_buscar_estabelecimentos
saude_client.buscar_estabelecimentos_por_tipo = _saude_buscar_por_tipo
saude_constants.TIPOS_URGENCIA = {
    "42": "Unidade móvel pré-hospitalar de urgência",
    "73": "Pronto atendimento",
    "76": "Central de regulação médica das urgências",
}
saude_tools.TIPOS_URGENCIA = saude_constants.TIPOS_URGENCIA


# The upstream municipal summary queried a national page of beds without a
# municipality filter and reported those totals as local. Keep only scoped
# CNES establishment counts until a municipality-filtered beds source exists.
saude_provider = next(p for p in mcp.providers if any(getattr(t, "_prefix", None) == "saude" for t in p._transforms))
saude_server = saude_provider._inner.server
for _name in ("resumo_rede_municipal", "buscar_estabelecimentos", "buscar_urgencias"):
    saude_server.remove_tool(_name)


@saude_server.tool(name="buscar_estabelecimentos")
async def saude_buscar_estabelecimentos(
    ctx: Context, codigo_municipio: str | None = None, codigo_uf: str | None = None,
    status: int | None = None, limit: int = 20, offset: int = 0,
) -> str:
    """Busca unidades no CNES e retorna lista compacta para chat."""
    municipio = _cnes_municipio(codigo_municipio)
    unidades = await saude_client.buscar_estabelecimentos(
        codigo_municipio=municipio, codigo_uf=codigo_uf, status=status,
        limit=min(max(limit, 1), 100), offset=max(offset, 0),
    )
    if not unidades:
        return "O CNES não retornou estabelecimentos para os filtros informados. Fonte: https://apidadosabertos.saude.gov.br/"
    linhas = [f"**Estabelecimentos CNES** · {len(unidades)} resultado(s)"]
    for unidade in unidades[:10]:
        nome = unidade.nome_fantasia or unidade.nome_razao_social or "Unidade sem nome"
        linhas.append(f"• **{nome}** · {unidade.descricao_tipo or 'tipo não informado'} · CNES {unidade.codigo_cnes or '—'}\n  {unidade.endereco or 'Endereço não informado'}")
    if len(unidades) > 10:
        linhas.append(f"Exibindo 10 de {len(unidades)} resultados.")
    linhas.append("Fonte: https://apidadosabertos.saude.gov.br/")
    return "\n".join(linhas)


@saude_server.tool(name="buscar_urgencias")
async def saude_buscar_urgencias(
    ctx: Context, codigo_municipio: str | None = None, codigo_uf: str | None = None,
    limit: int = 20, offset: int = 0,
) -> str:
    """Busca somente os tipos CNES classificados como atendimento/regulação de urgência."""
    if not codigo_municipio and not codigo_uf:
        return "Informe município ou UF para localizar unidades de urgência."
    unidades = []
    for codigo in saude_constants.TIPOS_URGENCIA:
        unidades.extend(await saude_client.buscar_estabelecimentos_por_tipo(
            codigo_tipo=codigo, codigo_municipio=codigo_municipio,
            codigo_uf=codigo_uf, status=1, limit=min(max(limit, 1), 100), offset=max(offset, 0),
        ))
    await _cnes_apply_type_labels(unidades)
    if not unidades:
        return "O CNES não retornou unidades classificadas para urgência nos filtros informados. Fonte: https://apidadosabertos.saude.gov.br/"
    linhas = [f"**Urgência no CNES** · {len(unidades)} unidade(s)"]
    for unidade in unidades[:10]:
        nome = unidade.nome_fantasia or unidade.nome_razao_social or "Unidade sem nome"
        linhas.append(f"• **{nome}** · {unidade.descricao_tipo or 'urgência'} · CNES {unidade.codigo_cnes or '—'}\n  {unidade.endereco or 'Endereço não informado'}")
    if len(unidades) > 10:
        linhas.append(f"Exibindo 10 de {len(unidades)} resultados.")
    linhas.append("Fonte: https://apidadosabertos.saude.gov.br/")
    return "\n".join(linhas)


@saude_server.tool(name="resumo_rede_municipal")
async def saude_resumo_rede_municipal(ctx: Context, codigo_municipio: str) -> str:
    """Resume estabelecimentos CNES ativos do município sem misturar totais nacionais."""
    unidades = await saude_client.buscar_estabelecimentos(codigo_municipio=codigo_municipio, status=1, limit=100)
    if not unidades:
        return f"Nenhum estabelecimento ativo retornado pelo CNES para o município {codigo_municipio}. Fonte: https://apidadosabertos.saude.gov.br/"
    tipos = {}
    for unidade in unidades:
        tipo = unidade.descricao_tipo or "Tipo não informado"
        tipos[tipo] = tipos.get(tipo, 0) + 1
    linhas = [f"**Rede de saúde — município {unidades[0].codigo_municipio or codigo_municipio}**", f"Estabelecimentos ativos retornados: {len(unidades)}"]
    linhas.extend(f"• {tipo}: {quantidade}" for tipo, quantidade in sorted(tipos.items()))
    linhas.extend(["Leitos e profissionais: não consolidados por município nesta fonte.", "Fonte: https://apidadosabertos.saude.gov.br/"])
    return "\n".join(linhas)


# BPS requires a server-side CATMAT or institution filter. Resolve descriptions
# through the official Compras CATMAT catalog, then query BPS by each code.
async def _bps_fetch_codes(codes, limite, offset):
    registros = []
    for code in codes:
        page_size = min(max(limite, 1), 500)
        page = max(offset, 0) // page_size + 1
        raw = await http_get(BPS_URL, params={"codigoCatmat": str(code), "tamanhoPagina": str(page_size), "pagina": str(page)})
        items = raw.get("bps", []) if isinstance(raw, dict) else []
        for item in items:
            registros.append(bps_client.ComprasBPS(
                ano_da_compra=str(item.get("anoCompra") or "") or None,
                data_da_compra=item.get("dataCompra"), nome_da_instituicao=item.get("nomeInstituicao"),
                cnpj_da_instituicao=item.get("cnpjInstituicao"), municipio_da_instituicao=item.get("municipio"),
                uf_da_instituicao=item.get("estado"), codigo_br=str(item.get("codigoCatmat") or code),
                descricao_catmat=item.get("descricaoItem"), unidade_de_fornecimento=item.get("unidadeFornecimento"),
                generico=item.get("generico"), anvisa=item.get("registroAnvisa"),
                modalidade_da_compra=item.get("modalidade"), tipo_da_compra=item.get("tipoCompra"),
                fornecedor=item.get("nomeFornecedor") or item.get("fornecedor"), cnpj_do_fornecedor=item.get("cnpjFornecedor"),
                fabricante=item.get("nomeFabricante"), quantidade_itens_comprados=item.get("quantidade"),
                preco_unitario=item.get("precoUnitario"), preco_total=item.get("precoTotal"),
            ))
    return bps_client.BPSResultado(total_retornado=len(registros), registros=registros)


async def _bps_por_catmat(codigo_catmat, limite=1000, offset=0):
    return await _bps_fetch_codes([codigo_catmat], limite, offset)


async def _bps_por_descricao(descricao, limite=1000, offset=0):
    catalogo = await catmat_client.buscar_material(descricao=descricao, pagina=1, tamanho=min(max(limite, 10), 100))
    codes = [str(item.codigo_item) for item in catalogo.itens if item.codigo_item][:5]
    if not codes:
        return bps_client.BPSResultado()
    return await _bps_fetch_codes(codes, limite, offset)


bps_client.buscar_por_catmat = _bps_por_catmat
bps_client.buscar_por_descricao = _bps_por_descricao


async def _bps_from_raw(items):
    registros = []
    for item in items:
        registros.append(bps_client.ComprasBPS(
            ano_da_compra=str(item.get("anoCompra") or "") or None, data_da_compra=item.get("dataCompra"),
            nome_da_instituicao=item.get("nomeInstituicao"), cnpj_da_instituicao=item.get("cnpjInstituicao"),
            municipio_da_instituicao=item.get("municipio"), uf_da_instituicao=item.get("estado"),
            codigo_br=str(item.get("codigoCatmat") or "") or None, descricao_catmat=item.get("descricaoItem"),
            unidade_de_fornecimento=item.get("unidadeFornecimento"), generico=item.get("generico"), anvisa=item.get("registroAnvisa"),
            modalidade_da_compra=item.get("modalidade"), tipo_da_compra=item.get("tipoCompra"), fornecedor=item.get("nomeFornecedor"),
            cnpj_do_fornecedor=item.get("cnpjFornecedor"), fabricante=item.get("nomeFabricante"),
            quantidade_itens_comprados=item.get("quantidade"), preco_unitario=item.get("precoUnitario"), preco_total=item.get("precoTotal"),
        ))
    return bps_client.BPSResultado(total_retornado=len(registros), registros=registros)


# Expose the BPS API's required filters directly. The upstream "all prices"
# and description tools omitted them, causing HTTP 400 or false empty matches.
bps_provider = next(p for p in mcp.providers if any(getattr(t, "_prefix", None) == "bps" for t in p._transforms))
bps_server = bps_provider._inner.server
for _bps_tool in ("consultar_precos_saude", "buscar_medicamento_bps", "buscar_catmat_bps"):
    bps_server.remove_tool(_bps_tool)


async def _bps_format(registros, titulo):
    if not registros:
        return f"{titulo}: nenhum registro encontrado para os filtros informados. Fonte: https://apidadosabertos.saude.gov.br/"
    linhas = [f"**{titulo}** · {len(registros)} registro(s)"]
    for item in registros[:8]:
        preco = f"R$ {item.preco_unitario:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".") if item.preco_unitario is not None else "—"
        local = ", ".join(x for x in [item.municipio_da_instituicao, item.uf_da_instituicao] if x) or "—"
        linhas.append(f"• **{item.descricao_catmat or 'Item'}** · CATMAT {item.codigo_br or '—'}\n  {preco} · {item.data_da_compra or 'data não informada'} · {local}")
    if len(registros) > 8:
        linhas.append(f"Exibindo 8 de {len(registros)} registros.")
    linhas.append("Fonte: https://apidadosabertos.saude.gov.br/")
    return "\n".join(linhas)


@bps_server.tool(name="consultar_precos_saude")
async def bps_consultar_precos_saude(ctx: Context, codigo_catmat: str | None = None, cnpj_instituicao: str | None = None, limite: int = 20, offset: int = 0) -> str:
    """Consulta preços BPS exigindo CATMAT ou CNPJ de instituição, conforme a API oficial."""
    if not codigo_catmat and not cnpj_instituicao:
        return "Informe codigo_catmat ou cnpj_instituicao para consultar o BPS. Use bps_buscar_catmat_bps para pesquisar por código."
    page_size = min(max(limite, 1), 500)
    params = {"tamanhoPagina": str(page_size), "pagina": str(max(offset, 0) // page_size + 1)}
    params["codigoCatmat" if codigo_catmat else "cnpjInstituicao"] = codigo_catmat or cnpj_instituicao
    raw = await http_get(BPS_URL, params=params)
    items = raw.get("bps", []) if isinstance(raw, dict) else []
    resultado = await _bps_from_raw(items)
    return await _bps_format(resultado.registros, "Preços no Banco de Preços em Saúde")


@bps_server.tool(name="buscar_catmat_bps")
async def bps_buscar_catmat_bps(ctx: Context, codigo_catmat: str, limite: int = 20, offset: int = 0) -> str:
    """Busca compras de saúde pelo código CATMAT no BPS."""
    resultado = await _bps_por_catmat(codigo_catmat, limite, offset)
    return await _bps_format(resultado.registros, f"BPS · CATMAT {codigo_catmat}")


@bps_server.tool(name="buscar_medicamento_bps")
async def bps_buscar_medicamento_bps(ctx: Context, descricao: str, codigo_catmat: str | None = None, limite: int = 20, offset: int = 0) -> str:
    """Busca medicamentos no BPS; para a API, descrição precisa ser resolvida em código CATMAT."""
    if not codigo_catmat:
        catalogo = await catmat_client.buscar_material(descricao=descricao, pagina=1, tamanho=20)
        codes = [str(item.codigo_item) for item in catalogo.itens if item.codigo_item]
        if not codes:
            return f"Não foi possível resolver “{descricao}” para um código CATMAT. A API oficial compara a descrição como filtro exato; informe codigo_catmat ou use o catálogo oficial: https://catalogo.compras.gov.br/cnbs-web/busca"
        codigo_catmat = codes[0]
    resultado = await _bps_por_catmat(codigo_catmat, limite, offset)
    return await _bps_format(resultado.registros, f"BPS · {descricao} · CATMAT {codigo_catmat}")


# The former CKAN endpoints return invalid/non-JSON responses after the SUS
# open-data portal migration. Return a concise, actionable status in chat.
opendatasus_provider = next(p for p in mcp.providers if any(getattr(t, "_prefix", None) == "opendatasus" for t in p._transforms))
opendatasus_server = opendatasus_provider._inner.server
for _name in ("consultar_srag", "consultar_vacinacao"):
    opendatasus_server.remove_tool(_name)


@opendatasus_server.tool(name="consultar_srag")
async def opendatasus_consultar_srag(ctx: Context, uf: str | None = None, ano: str | None = None, limite: int = 20) -> str:
    """Consulta registros SRAG quando a API de dados abertos responder em JSON."""
    try:
        return await opendatasus_tools.consultar_srag(ctx, uf=uf, ano=ano, limite=limite)
    except Exception:
        return "A consulta SRAG está temporariamente indisponível pela API. Consulte o conjunto oficial no Portal de Dados Abertos do SUS: https://dadosabertos.saude.gov.br/"


@opendatasus_server.tool(name="consultar_vacinacao")
async def opendatasus_consultar_vacinacao(ctx: Context, uf: str | None = None, municipio: str | None = None, limite: int = 20) -> str:
    """Consulta vacinação quando a API de dados abertos responder em JSON."""
    try:
        return await opendatasus_tools.consultar_vacinacao(ctx, uf=uf, municipio=municipio, limite=limite)
    except Exception:
        return "A consulta de vacinação está temporariamente indisponível pela API. Consulte o conjunto oficial no Portal de Dados Abertos do SUS: https://dadosabertos.saude.gov.br/"


# PFPB participation is not equivalent to a CNES establishment type. Read the
# Ministry's published participant workbook and cache it briefly in memory.
farmacia_provider = next(p for p in mcp.providers if any(getattr(t, "_prefix", None) == "farmacia_popular" for t in p._transforms))
farmacia_server = farmacia_provider._inner.server
for _name in ("buscar_farmacias", "farmacia_mais_proxima"):
    farmacia_server.remove_tool(_name)
_pfpb_rows = None
_pfpb_loaded_at = 0.0
_pfpb_updated = ""
_pfpb_url = "https://www.gov.br/saude/pt-br/composicao/sectics/farmacia-popular/publicacoes/farmacias-participante-do-programa-farmacia-popular/%40%40download/file"
_pfpb_page = "https://www.gov.br/saude/pt-br/composicao/sectics/farmacia-popular/publicacoes/farmacias-participante-do-programa-farmacia-popular/view"
_ibge_uf_siglas = {"11":"RO","12":"AC","13":"AM","14":"RR","15":"PA","16":"AP","17":"TO","21":"MA","22":"PI","23":"CE","24":"RN","25":"PB","26":"PE","27":"AL","28":"SE","29":"BA","31":"MG","32":"ES","33":"RJ","35":"SP","41":"PR","42":"SC","43":"RS","50":"MS","51":"MT","52":"GO","53":"DF"}


def _load_pfpb_workbook():
    from openpyxl import load_workbook
    request = Request(_pfpb_url, headers={"User-Agent": "Hermes-MCP-Brasil/1.0"})
    with urlopen(request, timeout=30) as response:
        content = response.read()
    workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    sheet = workbook.active
    updated = str(sheet.cell(row=3, column=1).value or "").replace("Data :", "").strip()
    rows = list(sheet.iter_rows(min_row=5, values_only=True))
    workbook.close()
    return [tuple(str(value or "").strip() for value in row[:6]) for row in rows if any(row[:6])], updated


async def _pfpb_data():
    global _pfpb_rows, _pfpb_loaded_at, _pfpb_updated
    if _pfpb_rows is None or time.time() - _pfpb_loaded_at > 21600:
        _pfpb_rows, _pfpb_updated = await asyncio.to_thread(_load_pfpb_workbook)
        _pfpb_loaded_at = time.time()
    return _pfpb_rows


async def _pfpb_filter(codigo_municipio=None, codigo_uf=None, municipio=None):
    nome, uf = municipio, codigo_uf
    if codigo_municipio:
        codigo = str(codigo_municipio).strip()
        if codigo.isdigit() and len(codigo) == 6:
            all_municipios = await http_get("https://servicodados.ibge.gov.br/api/v1/localidades/municipios")
            match = next((item for item in all_municipios if str(item.get("id", "")).startswith(codigo)), None)
            if match:
                nome = match.get("nome")
                uf = (((match.get("microrregiao") or {}).get("mesorregiao") or {}).get("UF") or {}).get("sigla")
        else:
            local = await http_get(f"https://servicodados.ibge.gov.br/api/v1/localidades/municipios/{codigo}")
            nome = local.get("nome") if isinstance(local, dict) else nome
            uf = (((local.get("microrregiao") or {}).get("mesorregiao") or {}).get("UF") or {}).get("sigla") if isinstance(local, dict) else uf
    if uf and uf.isdigit():
        uf = _ibge_uf_siglas.get(uf, uf)
    rows = await _pfpb_data()
    normalize = lambda value: unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode().upper().strip()
    return [row for row in rows if (not nome or normalize(row[4]) == normalize(nome)) and (not uf or normalize(row[5]) == normalize(uf))]


async def _pfpb_format(ctx, codigo_municipio=None, codigo_uf=None, municipio=None, limit=10):
    try:
        rows = await _pfpb_filter(codigo_municipio, codigo_uf, municipio)
    except Exception:
        return f"Não consegui consultar a lista oficial de participantes do Farmácia Popular agora. Fonte: {_pfpb_page}"
    if codigo_uf is None and municipio is None and codigo_municipio is None:
        return "Informe município ou UF para filtrar os participantes do Farmácia Popular."
    if not rows:
        return f"Nenhuma farmácia participante consta na lista oficial para os filtros informados. A lista tem atualização periódica. Fonte: {_pfpb_page}"
    linhas = [f"**Farmácia Popular** · {len(rows)} participante(s) · lista de {_pfpb_updated or 'data não informada'}"]
    for cnpj, razao, endereco, bairro, cidade, estado in rows[:min(max(limit, 1), 10)]:
        linhas.append(f"• **{razao}** · CNPJ {cnpj}\n  {endereco}{', ' + bairro if bairro else ''} · {cidade}/{estado}")
    if len(rows) > min(max(limit, 1), 10):
        linhas.append(f"Exibindo até {min(max(limit, 1), 10)} resultados.")
    linhas.append("Fonte: " + _pfpb_page)
    return "\n".join(linhas)


@farmacia_server.tool(name="buscar_farmacias")
async def farmacia_buscar_farmacias(ctx: Context, codigo_municipio: str | None = None, codigo_uf: str | None = None, limit: int = 10, offset: int = 0, municipio: str | None = None) -> str:
    """Lista participantes do PFPB a partir da planilha oficial do Ministério da Saúde."""
    return await _pfpb_format(ctx, codigo_municipio, codigo_uf, municipio, limit)


@farmacia_server.tool(name="farmacia_mais_proxima")
async def farmacia_mais_proxima(ctx: Context, codigo_municipio: str, limit: int = 10) -> str:
    """Lista participantes do PFPB no município, conforme a lista oficial vigente."""
    return await _pfpb_format(ctx, codigo_municipio=codigo_municipio, limit=limit)


# Immunization statistics are hosted by an upstream Elasticsearch service that
# currently times out. Preserve the tools and return a useful source status.
imunizacao_provider = next(p for p in mcp.providers if any(getattr(t, "_prefix", None) == "imunizacao" for t in p._transforms))
imunizacao_server = imunizacao_provider._inner.server
for _name in ("estatisticas_por_vacina", "estatisticas_por_faixa_etaria", "buscar_vacinacao"):
    imunizacao_server.remove_tool(_name)
_imunizacao_source = "https://dadosabertos.saude.gov.br/"


@imunizacao_server.tool(name="estatisticas_por_vacina")
async def imunizacao_estatisticas_por_vacina(ctx: Context, uf: str | None = None, municipio_ibge: str | None = None) -> str:
    try:
        return await imunizacao_tools.estatisticas_por_vacina(ctx, uf=uf, municipio_ibge=municipio_ibge)
    except Exception:
        return f"Estatísticas por vacina indisponíveis na API de imunização neste momento. Fonte: {_imunizacao_source}"


@imunizacao_server.tool(name="estatisticas_por_faixa_etaria")
async def imunizacao_estatisticas_por_faixa_etaria(ctx: Context, uf: str | None = None, municipio_ibge: str | None = None) -> str:
    try:
        return await imunizacao_tools.estatisticas_por_faixa_etaria(ctx, uf=uf, municipio_ibge=municipio_ibge)
    except Exception:
        return f"Estatísticas de vacinação por faixa etária indisponíveis na API de imunização neste momento. Fonte: {_imunizacao_source}"


@imunizacao_server.tool(name="buscar_vacinacao")
async def imunizacao_buscar_vacinacao(ctx: Context, uf: str | None = None, municipio: str | None = None, vacina: str | None = None, dose: str | None = None, limite: int = 20) -> str:
    try:
        return await imunizacao_tools.buscar_vacinacao(ctx, uf=uf, municipio=municipio, vacina=vacina, dose=dose, limite=limite)
    except Exception:
        return f"Registros de vacinação indisponíveis na API de imunização neste momento. Consulte os conjuntos oficiais: {_imunizacao_source}"

# Without a BRAPI_TOKEN, brapi.dev only exposes four sandbox tickers. Keep the
# public blue-chips schema and return those explicitly as a partial result;
# with a token, query each symbol separately to respect current per-request
# limits across plan tiers.
b3_provider = next(
    provider for provider in mcp.providers
    if any(getattr(transform, "_prefix", None) == "b3" for transform in provider._transforms)
)
b3_server = b3_provider._inner.server
b3_server.remove_tool("blue_chips")


@b3_server.tool(name="blue_chips")
async def blue_chips() -> str:
    """Cotações de blue chips; sem BRAPI_TOKEN, retorna apenas os quatro tickers de teste da brapi.dev."""
    results = []
    has_token = bool(os.environ.get("BRAPI_TOKEN", "").strip())
    free_tickers = {"PETR4", "VALE3", "ITUB4", "MGLU3"}
    tickers = b3_tools.BLUE_CHIPS if has_token else tuple(
        ticker for ticker in b3_tools.BLUE_CHIPS if ticker in free_tickers
    )
    for ticker in tickers:
        results.extend(await b3_client.cotacao(ticker))

    if not results:
        if not has_token:
            return "A brapi.dev não retornou os tickers de teste. Configure BRAPI_TOKEN para consultar as blue chips."
        return "Nenhuma cotação de blue chips foi retornada pela brapi.dev; verifique o token e o plano."

    rows = [
        (
            item.get("symbol") or "—",
            b3_tools.format_brl(float(item.get("regularMarketPrice") or 0)),
            b3_tools._fmt_pct(item.get("regularMarketChangePercent")),
            b3_tools.format_number_br(int(item.get("regularMarketVolume") or 0), 0),
        )
        for item in results
    ]
    table = b3_tools.markdown_table(["Ticker", "Preço", "Var.%", "Volume"], rows)
    limitation = "\n\nSem BRAPI_TOKEN: exibindo somente PETR4, VALE3, ITUB4 e MGLU3, disponíveis para teste sem chave."
    return f"**Blue chips B3 — {len(results)} ativo(s)**\n\n{table}{'' if has_token else limitation}"

# Keep the upstream tool name and arguments, while returning the period and a
# reproducible primary-source URL. Each MCP Brasil feature is mounted as a
# separate provider, so replace the tool on the IBGE feature server itself.
ibge_provider = next(
    provider for provider in mcp.providers
    if any(getattr(transform, "_prefix", None) == "ibge" for transform in provider._transforms)
)
ibge_server = ibge_provider._inner.server
ibge_server.remove_tool("consultar_agregado")


@ibge_server.tool(name="consultar_agregado")
async def ibge_consultar_agregado(
    indicador: str = "",
    agregado_id: int = 0,
    variavel_id: int = 0,
    nivel: str = "estado",
    localidade: str = "all",
    periodos: str = "-1",
) -> str:
    """Consulta indicadores agregados do IBGE e devolve período e link direto da API.

    Indicadores comuns: populacao, pib, pib_per_capita e area_territorial.
    O padrão retorna o período mais recente; use periodos='-6' ou anos explícitos
    para uma série histórica. Para outros agregados, informe agregado_id e variavel_id.
    """
    if indicador and indicador in ibge_tools.AGREGADOS_POPULARES:
        info = ibge_tools.AGREGADOS_POPULARES[indicador]
        agregado_id = int(info["id"])
        variavel_id = int(info["variavel"])
        if indicador == "pib_per_capita" and nivel != "pais":
            nivel, localidade = "pais", "all"

    if not agregado_id or not variavel_id:
        available = ", ".join(ibge_tools.AGREGADOS_POPULARES)
        return f"Informe indicador ({available}) ou agregado_id e variavel_id."

    nivel_codigo = ibge_client.NIVEIS_TERRITORIAIS.get(nivel)
    if nivel_codigo is None:
        allowed = ", ".join(ibge_client.NIVEIS_TERRITORIAIS)
        return f"Nível territorial inválido: {nivel}. Use: {allowed}."

    localidades = f"{nivel_codigo}[{localidade}]"
    url = (f"{ibge_client.AGREGADOS_URL}/{agregado_id}/periodos/"
           f"{quote(periodos, safe='|-')}/variaveis/{variavel_id}")
    payload = await ibge_client.http_get(url, params={"localidades": localidades})
    rows = []
    variable_name = ""
    if isinstance(payload, list):
        for variable in payload:
            if not isinstance(variable, dict):
                continue
            variable_name = variable.get("variavel") or variable_name
            for result in variable.get("resultados", []):
                for series in result.get("series", []):
                    name = (series.get("localidade") or {}).get("nome", "")
                    for period, value in (series.get("serie") or {}).items():
                        rows.append((str(period), str(name), str(value or "—")))

    if not rows:
        return "Nenhum dado encontrado para os parâmetros informados."

    # Return the human-readable SIDRA table page. The API URL responds with JSON;
    # Telegram's link handling downloads it as a .json attachment in chat.
    source_url = f"https://sidra.ibge.gov.br/tabela/{agregado_id}"
    table = ibge_tools.markdown_table(["Período", "Localidade", "Valor"], rows)
    label = variable_name or str(agregado_id)
    return (f"{label} — fonte: IBGE/SIDRA, tabela {agregado_id}, variável {variavel_id}.\n"
            f"Tabela oficial no SIDRA: {source_url}\n\n{table}")

# The upstream endpoints below were retired. These replacement routes and
# response envelopes are documented by the agencies and verified at startup.
senado_client.LEGISLATURA_URL = (
    "https://legis.senado.leg.br/dadosabertos/plenario/lista/legislaturas.json"
)
tce_ce_client.MUNICIPIOS_URL = "https://api-dados-abertos.tce.ce.gov.br/sim/municipios"
siconfi_client.SICONFI_API_BASE = "https://apidatalake.tesouro.gov.br/ords/cdwhprd/siconfi/tt"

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


tce_es_client.buscar_obras = _tce_es_buscar_obras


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


atlas_client.listar_temas = _atlas_listar_temas
atlas_client.listar_fontes = _atlas_listar_fontes
atlas_client.listar_unidades = _atlas_listar_unidades
atlas_client.listar_periodicidades = _atlas_listar_periodicidades


async def _atlas_consultar_tema(tema_id: int):
    return next((tema for tema in await _atlas_listar_temas() if tema.id == tema_id), None)


atlas_client.consultar_tema = _atlas_consultar_tema


def _atlas_serie(row: dict) -> AtlasSerie:
    return AtlasSerie(id=row["id"], titulo=row["Titulo"])


async def _atlas_listar_series(tema_id: int) -> list[AtlasSerie]:
    return [_atlas_serie(row) for row in await _atlas_cms_catalog("series")
            if row.get("tema_id") == tema_id and row.get("Titulo")]


async def _atlas_consultar_serie(serie_id: int):
    row = next((item for item in await _atlas_cms_catalog("series") if item.get("id") == serie_id), None)
    return _atlas_serie(row) if row else None


atlas_client.listar_series = _atlas_listar_series
atlas_client.consultar_serie = _atlas_consultar_serie

_ATLAS_VALUES_URL = "https://www.ipea.gov.br/dados-api/series-values"
_ATLAS_REGION_NAMES = {1: "Norte", 2: "Nordeste", 3: "Sudeste", 4: "Sul", 5: "Centro-Oeste"}
_UF_IBGE = {
    "RO": 11, "AC": 12, "AM": 13, "RR": 14, "PA": 15, "AP": 16, "TO": 17,
    "MA": 21, "PI": 22, "CE": 23, "RN": 24, "PB": 25, "PE": 26, "AL": 27,
    "SE": 28, "BA": 29, "MG": 31, "ES": 32, "RJ": 33, "SP": 35, "PR": 41,
    "SC": 42, "RS": 43, "MS": 50, "MT": 51, "GO": 52, "DF": 53,
}
_ATLAS_UF_NAMES = {code: uf for uf, code in _UF_IBGE.items()}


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


atlas_client.consultar_valores = _atlas_consultar_valores
atlas_client.consultar_valores_por_regioes = _atlas_consultar_valores_por_regioes


async def _senado_legislatura_vigente():
    data = await senado_client._get(senado_client.LEGISLATURA_URL)
    raw = senado_client._deep_get(data, "ListaLegislatura", "Legislaturas", "Legislatura")
    legislaturas = senado_client._ensure_list(raw)
    today = date.today().isoformat()
    vigente = next(
        (item for item in legislaturas
         if item.get("DataInicio", "9999") <= today <= item.get("DataFim", "0000")),
        None,
    )
    return senado_client._parse_legislatura(vigente) if vigente else None


senado_client.legislatura_atual = _senado_legislatura_vigente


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


tce_ce_client.listar_municipios = _tce_ce_listar_municipios_compat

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


tcu_client.http_get = _tcu_http_get_compat

_PIX_ODATA = "https://olinda.bcb.gov.br/olinda/servico/Pix_DadosAbertos/versao/v1/odata/"
_REGION_SIGLAS = {"N": "N", "NE": "NE", "SE": "SE", "S": "S", "CO": "CO"}
_PIX_SELECT = (
    "AnoMes", "PAG_PFPJ", "REC_PFPJ", "PAG_REGIAO", "REC_REGIAO", "PAG_IDADE",
    "REC_IDADE", "FORMAINICIACAO", "NATUREZA", "FINALIDADE", "VALOR", "QUANTIDADE",
)
_MED_SELECT = (
    "AnoMes", "QtdePixcontestados", "Qtdecontestacoesaceitas", "Qtdecontestacoesrejeitadas",
    "ValorPixcontestadosaceitos", "QuantidadedevolvidaintegralmentepormeiodoMED",
    "ValorPixdevolvidosintegralmente", "QuantidadedevolvidaparcialmentepormeiodoMED",
    "ValorPixdevolvidosparcialmente", "ValorPixresidualnaodevolvido", "PercentualdeDevolucao",
)

def _parse_materia_resumo(raw: dict) -> MateriaResumo:
    """Map current Dados Abertos keys while retaining compatibility with older responses."""
    numero = raw.get("Numero") or raw.get("NumeroMateria")
    if numero is not None:
        numero = str(numero).lstrip("0") or "0"
    return MateriaResumo(
        codigo=_as_text(raw.get("Codigo") or raw.get("CodigoMateria")),
        sigla_tipo=_as_text(
            raw.get("Sigla")
            or raw.get("SiglaTipoMateria")
            or raw.get("DescricaoSubtipoMateria")
        ),
        numero=_as_text(numero),
        ano=_as_text(raw.get("Ano") or raw.get("AnoMateria")),
        ementa=_as_text(
            raw.get("Ementa")
            or raw.get("EmentaMateria")
            or (raw.get("DadosBasicosMateria") or {}).get("EmentaMateria")
        ),
        data_apresentacao=_as_text(raw.get("Data") or raw.get("DataApresentacao")),
        autor=_as_text(raw.get("Autor") or raw.get("NomeAutor")),
        situacao=_as_text(
            raw.get("Situacao")
            or raw.get("DescricaoSituacao")
            or _nested(raw, "SituacaoAtual", "Autuacoes", "Situacao", "DescricaoSituacao")
        ),
    )


def _as_text(value: object) -> str | None:
    return None if value is None else str(value)


def _nested(value: object, *keys: str) -> object | None:
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


senado_client._parse_materia_resumo = _parse_materia_resumo

_parse_materia_detalhe = senado_client._parse_materia_detalhe


def _parse_materia_detalhe_atual(raw: dict) -> senado_client.MateriaDetalhe:
    """Map the Senate detail service's current IdentificacaoMateria/DadosBasicosMateria shape."""
    materia = _nested(raw, "DetalheMateria", "Materia") or raw
    identificacao = materia.get("IdentificacaoMateria") or {}
    if not identificacao:
        return _parse_materia_detalhe(raw)
    dados = materia.get("DadosBasicosMateria") or {}
    numero = identificacao.get("NumeroMateria")
    numero = str(numero).lstrip("0") or "0" if numero is not None else None
    tramitando = identificacao.get("IndicadorTramitando")
    situacao = "Em tramitação" if tramitando == "Sim" else "Fora de tramitação" if tramitando == "Não" else None
    origem = materia.get("OrigemMateria") or {}
    return senado_client.MateriaDetalhe(
        codigo=identificacao.get("CodigoMateria"),
        sigla_tipo=identificacao.get("SiglaSubtipoMateria") or identificacao.get("DescricaoSubtipoMateria"),
        numero=numero,
        ano=identificacao.get("AnoMateria"),
        ementa=dados.get("EmentaMateria"),
        ementa_completa=dados.get("ExplicacaoEmentaMateria"),
        data_apresentacao=dados.get("DataApresentacao"),
        autor=dados.get("Autor"),
        situacao=situacao,
        casa_origem=origem.get("SiglaCasaOrigem") or dados.get("CasaIniciadoraNoLegislativo"),
    )


senado_client._parse_materia_detalhe = _parse_materia_detalhe_atual


async def _tramitacao_materia_atual(codigo: str) -> list[senado_client.Tramitacao]:
    """Read current Senado InformeLegislativo records from the movements service."""
    data = await senado_client._get(f"{senado_client.MATERIA_URL}/movimentacoes/{codigo}")
    autuacoes = _nested(data, "MovimentacaoMateria", "Materia", "Autuacoes", "Autuacao")
    events: list[senado_client.Tramitacao] = []
    for autuacao in senado_client._ensure_list(autuacoes):
        informes = _nested(autuacao, "InformesLegislativos", "InformeLegislativo")
        for informe in senado_client._ensure_list(informes):
            local = informe.get("Local") or {}
            situacao = informe.get("SituacaoIniciada") or {}
            events.append(senado_client.Tramitacao(
                data=informe.get("Data"),
                descricao=informe.get("Descricao"),
                local=local.get("SiglaLocal") or local.get("NomeLocal"),
                situacao=situacao.get("DescricaoSituacao") or situacao.get("SiglaSituacao"),
            ))
    return events


senado_client.tramitacao_materia = _tramitacao_materia_atual


def _parse_deputado(raw: dict) -> camara_client.Deputado:
    """Map current Câmara detail responses, where active status is nested."""
    status = raw.get("ultimoStatus") or {}
    gabinete = status.get("gabinete") or {}
    return camara_client.Deputado(
        id=raw.get("id") or status.get("id"),
        nome=status.get("nomeEleitoral") or status.get("nome") or raw.get("nome") or raw.get("nomeCivil"),
        sigla_partido=status.get("siglaPartido") or raw.get("siglaPartido"),
        sigla_uf=status.get("siglaUf") or raw.get("siglaUf"),
        email=status.get("email") or gabinete.get("email") or raw.get("email"),
        foto=status.get("urlFoto") or raw.get("urlFoto"),
        legislatura=status.get("idLegislatura") or raw.get("idLegislatura"),
    )


camara_client._parse_deputado = _parse_deputado


def _senador_telefone(raw: dict) -> str | None:
    telefones = _nested(raw, "Parlamentar", "Telefones", "Telefone")
    if isinstance(telefones, dict):
        telefones = [telefones]
    if isinstance(telefones, list):
        for telefone in telefones:
            numero = telefone.get("NumeroTelefone") if isinstance(telefone, dict) else None
            if numero:
                return str(numero)
    return None


_parse_senador_detalhe = senado_client._parse_senador_detalhe


def _parse_senador_detalhe_telefone(raw: dict) -> senado_client.SenadorDetalhe:
    detalhe = _parse_senador_detalhe(raw)
    if detalhe.telefone:
        return detalhe
    telefone = _senador_telefone(raw)
    return detalhe.model_copy(update={"telefone": telefone})


senado_client._parse_senador_detalhe = _parse_senador_detalhe_telefone


_parse_votacao_resumo = senado_client._parse_votacao_resumo


def _parse_votacao_resumo_atual(raw: dict) -> senado_client.VotacaoResumo:
    """Map the Senate's current nested plenary date and the senator's own vote."""
    parsed = _parse_votacao_resumo(raw)
    sessao = raw.get("SessaoPlenaria") or {}
    return parsed.model_copy(update={
        "data": parsed.data or sessao.get("DataSessao"),
        "resultado": raw.get("SiglaDescricaoVoto") or parsed.resultado or raw.get("DescricaoResultado"),
    })


senado_client._parse_votacao_resumo = _parse_votacao_resumo_atual


_parse_relatoria = senado_client._parse_relatoria


def _parse_relatoria_atual(raw: dict) -> senado_client.Relatoria:
    """Accept field names returned by the live Senate relatorias endpoint."""
    parsed = _parse_relatoria(raw)
    tramitando = raw.get("tramitando")
    current = tramitando is True or str(tramitando or "").strip().casefold() in {"s", "sim", "true", "1"}
    finished = str(tramitando or "").strip().casefold() in {"n", "não", "nao", "false", "0"}
    return parsed.model_copy(update={
        "identificacao": parsed.identificacao or raw.get("identificacaoProcesso"),
        "ementa": parsed.ementa or raw.get("ementaProcesso"),
        "autor": parsed.autor or raw.get("nomeParlamentar") or raw.get("nomeCompleto"),
        "tramitando": parsed.tramitando if parsed.tramitando is not None else (True if current else False if finished else None),
    })


senado_client._parse_relatoria = _parse_relatoria_atual


_SENADO_ADMIN_BASE = "https://adm.senado.gov.br/adm-dadosabertos"


def _senado_admin_request(path: str, params: dict | None = None) -> dict:
    query = f"?{urlencode(params)}" if params else ""
    request = Request(
        f"{_SENADO_ADMIN_BASE}{path}{query}",
        headers={"Accept": "application/json", "User-Agent": "Hermes-Agent/1.0"},
    )
    with urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise ValueError("resposta da API administrativa do Senado não está no formato esperado")
    return payload


async def _senado_admin_get(path: str, params: dict | None = None) -> dict:
    return await asyncio.to_thread(_senado_admin_request, path, params)


@mcp.tool
async def camara_perfil_deputado_completo(deputado_id: int) -> str:
    """Retorna perfil parlamentar e dados públicos do gabinete de um deputado federal."""
    raw = await camara_client._get(f"{camara_client.DEPUTADOS_URL}/{deputado_id}")
    if not isinstance(raw, dict):
        return f"Deputado com ID {deputado_id} não encontrado na API da Câmara."
    status = raw.get("ultimoStatus") or {}
    gabinete = status.get("gabinete") or {}
    lines = [
        f"**{status.get('nomeEleitoral') or status.get('nome') or raw.get('nomeCivil') or 'Deputado'}**",
        f"- Nome civil: {raw.get('nomeCivil') or '—'}",
        f"- Partido/UF: {status.get('siglaPartido') or '—'} / {status.get('siglaUf') or '—'}",
        f"- Situação: {status.get('situacao') or '—'}; condição: {status.get('condicaoEleitoral') or '—'}",
        f"- Legislatura: {status.get('idLegislatura') or '—'}; início: {status.get('data') or '—'}",
        f"- Gabinete: {gabinete.get('nome') or '—'}, prédio {gabinete.get('predio') or '—'}, sala {gabinete.get('sala') or '—'}",
        f"- Telefone: {gabinete.get('telefone') or '—'}",
        f"- Email: {status.get('email') or gabinete.get('email') or '—'}",
        f"- Naturalidade: {raw.get('municipioNascimento') or '—'} / {raw.get('ufNascimento') or '—'}; escolaridade: {raw.get('escolaridade') or '—'}",
        f"- Foto: {status.get('urlFoto') or '—'}",
        f"- Fonte: {raw.get('uri') or f'{camara_client.DEPUTADOS_URL}/{deputado_id}'}",
    ]
    return "\n".join(lines)


@mcp.tool
async def senado_perfil_senador_completo(codigo: str) -> str:
    """Retorna perfil público, contato, dados de mandato e página oficial do senador."""
    if not codigo.isdigit():
        return "Informe o código numérico do senador retornado pela lista oficial."
    raw = await senado_client._get(f"{senado_client.SENADORES_URL}/{codigo}")
    detalhe = _nested(raw, "DetalheParlamentar", "Parlamentar")
    if not isinstance(detalhe, dict):
        return f"Senador com código {codigo} não encontrado na API do Senado."
    identidade = detalhe.get("IdentificacaoParlamentar") or {}
    basicos = detalhe.get("DadosBasicosParlamentar") or {}
    telefones = detalhe.get("Telefones", {}).get("Telefone", [])
    if isinstance(telefones, dict):
        telefones = [telefones]
    telefone = next((t.get("NumeroTelefone") for t in telefones if isinstance(t, dict) and t.get("NumeroTelefone")), None)
    mandato = detalhe.get("UltimoMandato") or {}
    primeiro = mandato.get("PrimeiroExercicio") or {}
    segundo = mandato.get("SegundoExercicio") or {}
    admin_record: dict = {}
    admin_note: str | None = None
    try:
        admin_payload = await _senado_admin_get(f"/api/v1/senadores/{quote(codigo, safe='')}")
        admin_rows = admin_payload.get("data")
        if str(admin_payload.get("statusCode")) == "200" and isinstance(admin_rows, list) and admin_rows and isinstance(admin_rows[0], dict):
            admin_record = admin_rows[0]
        else:
            admin_note = "dados administrativos complementares indisponíveis"
    except (URLError, TimeoutError, ValueError) as exc:
        admin_note = f"dados administrativos complementares indisponíveis: {exc}"
    mandate_text = admin_record.get("mandato") or " / ".join(
        value for value in (primeiro.get("DataInicio"), segundo.get("DataFim")) if value
    ) or "não informado pela fonte"
    admin_phone = admin_record.get("telefones")
    address = admin_record.get("endereco") or basicos.get("EnderecoParlamentar") or "—"
    lines = [
        f"**{admin_record.get('nomeParlamentar') or identidade.get('NomeParlamentar') or 'Senador'}**",
        f"- Nome completo: {identidade.get('NomeCompletoParlamentar') or '—'}",
        f"- Partido/UF: {admin_record.get('partido') or identidade.get('SiglaPartidoParlamentar') or '—'} / {admin_record.get('uf') or identidade.get('UfParlamentar') or '—'}",
        f"- Situação: {admin_record.get('titularSuplente') or '—'}",
        f"- Mandato: {mandate_text}",
        f"- Naturalidade: {basicos.get('Naturalidade') or '—'} / {basicos.get('UfNaturalidade') or '—'}",
        f"- Email: {admin_record.get('email') or identidade.get('EmailParlamentar') or '—'}; telefone: {admin_phone or telefone or '—'}",
        f"- Endereço parlamentar: {address}",
        f"- Página: {identidade.get('UrlPaginaParlamentar') or '—'}",
        f"- Foto: {identidade.get('UrlFotoParlamentar') or '—'}",
        f"- Fonte: https://legis.senado.leg.br/dadosabertos/senador/{codigo}",
        f"- Dados administrativos: {_SENADO_ADMIN_BASE}/api/v1/senadores/{quote(codigo, safe='')}",
    ]
    if admin_note:
        lines.append(f"- Observação: {admin_note}")
    return "\n".join(lines)


@mcp.tool
async def senado_despesas_senador(codigo: int, ano: int | None = None) -> str:
    """Consulta gastos agrupados de um senador na API administrativa oficial do Senado.

    Retorna totais da CEAPS, despesas fora da cota, benefícios e quadro de pessoal.
    Omissão do ano consulta o exercício mais recente disponibilizado pelo Senado.
    """
    if codigo < 1:
        return "Informe um código parlamentar positivo do Senado."
    path = f"/api/v1/senadores/{codigo}/recursos-utilizados"
    params = {"ano": ano} if ano is not None else None
    url = f"{_SENADO_ADMIN_BASE}{path}" + (f"?{urlencode(params)}" if params else "")

    try:
        payload = await _senado_admin_get(path, params)
    except (URLError, TimeoutError) as exc:
        return f"O Senado não respondeu à consulta de despesas: {exc}"
    except ValueError as exc:
        return f"Não foi possível interpretar a resposta de despesas do Senado: {exc}"

    if str(payload.get("statusCode")) != "200":
        return f"A API de despesas do Senado respondeu {payload.get('statusCode', 'sem código')}: {payload.get('msg') or 'erro sem detalhe'}"
    records = payload.get("data")
    if not isinstance(records, list) or not records:
        return f"A API do Senado não retornou gastos para o código {codigo} no ano informado."
    record = records[0]
    parlamentar = record.get("parlamentar") or {}
    cotas = record.get("cotas") or {}
    fora_cota = record.get("gastosNaoInclusos") or {}

    def money(value: object) -> str:
        try:
            return f"R$ {float(value):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
        except (TypeError, ValueError):
            return "—"

    def expense_table(title: str, section: dict) -> list[str]:
        lines = [f"**{title}**", "| Categoria | Valor |", "|---|---:|"]
        for item in section.get("despesas", []):
            if isinstance(item, dict):
                category = str(item.get("recurso") or "—").replace("|", "\\|").replace("\n", " ")
                lines.append(f"| {category} | {money(item.get('valor'))} |")
        lines.append(f"**Total: {money(section.get('totalValor'))}**")
        return lines

    result_year = record.get("ano") or ano or "mais recente"
    lines = [
        f"**Gastos de {parlamentar.get('nome') or f'senador {codigo}'} — {result_year}**",
        f"Partido/UF: {parlamentar.get('partido') or '—'} / {parlamentar.get('estado') or '—'}",
        "",
        *expense_table("CEAPS — despesas dentro da cota", cotas),
        "",
        *expense_table("Despesas fora da cota", fora_cota),
    ]
    benefits = record.get("beneficios") or []
    if benefits:
        lines.extend(("", "**Benefícios**"))
        lines.extend(f"- {item.get('beneficio') or '—'}: {item.get('utilizacao') or '—'}" for item in benefits if isinstance(item, dict))
    personnel = record.get("pessoal") or []
    if personnel:
        lines.extend(("", "**Quadro de pessoal**"))
        lines.extend(
            f"- {item.get('local') or '—'}: {item.get('quantidadeTotalEscritorio') or item.get('quantidade') or 0} vínculo(s)"
            for item in personnel if isinstance(item, dict)
        )
    lines.extend(("", f"Fonte: {url}"))
    return "\n".join(lines)


@mcp.tool
async def senado_consultar_materia(consulta: str) -> str:
    """Pesquisa processos legislativos do Senado por identificador ou assunto; informa situação e links oficiais."""
    match = re.search(r"\b([A-Z]{2,5})\s*(\d+)\s*/\s*(\d{4})\b", consulta, re.IGNORECASE)
    if match:
        params = {"sigla": match.group(1).upper(), "numero": match.group(2), "ano": int(match.group(3))}
    else:
        params = {"termo": consulta.strip()}
    records = await senado_client._get(f"{SENADO_API_BASE}/processo", params)
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or not records:
        return "Nenhuma matéria encontrada no Senado para esses critérios."
    lines = [f"**Senado — {min(len(records), 5)} projeto(s)/matéria(s)**"]
    for item in records[:5]:
        if not isinstance(item, dict):
            continue
        ident = item.get("identificacao") or "Matéria sem identificação"
        status = item.get("situacaoAtual") or "Situação não informada"
        date_text = item.get("dataApresentacao") or "Data não informada"
        link = f"{SENADO_API_BASE}/processo/{item.get('id')}" if item.get("id") else item.get("urlDocumento")
        lines.extend(("", f"**Projeto/matéria: {ident}**", str(item.get("apelido") or item.get("ementa") or "Ementa não informada"),
                      f"Situação: {status} · apresentado em {date_text}"))
        if item.get("autoria"):
            lines.append(f"Autoria: {item['autoria']}")
        if link:
            lines.append(f"Fonte: {link}")
        if item.get("urlDocumento") and item.get("urlDocumento") != link:
            lines.append(f"Documento: {item['urlDocumento']}")
    return "\n".join(lines)


senado_provider = next(
    provider for provider in mcp.providers
    if any(getattr(transform, "_prefix", None) == "senado" for transform in provider._transforms)
)
senado_server = senado_provider._inner.server
senado_server.remove_tool("buscar_materia")
senado_server.remove_tool("detalhe_materia")


@senado_server.tool(name="buscar_materia")
async def senado_buscar_materia_atualizada(
    sigla_tipo: str | None = None,
    numero: str | None = None,
    ano: str | None = None,
    keywords: str | None = None,
    tramitando: bool = False,
) -> str:
    """Busca matérias no endpoint atual de processos legislativos do Senado; retorna resultados compactos com link oficial."""
    params: dict[str, object] = {}
    if sigla_tipo:
        params["sigla"] = sigla_tipo.upper()
    if numero:
        params["numero"] = numero
    if ano:
        params["ano"] = int(ano)
    if keywords:
        params["termo"] = keywords
    if tramitando:
        params["tramitando"] = "S"
    records = await senado_client._get(f"{SENADO_API_BASE}/processo", params)
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or not records:
        return "Nenhuma matéria encontrada no Senado para esses filtros."
    lines = [f"**Senado — {min(len(records), 5)} projeto(s)/matéria(s)**"]
    for item in records[:5]:
        if not isinstance(item, dict):
            continue
        ident = item.get("identificacao") or "Matéria sem identificação"
        summary = item.get("apelido") or item.get("ementa") or "Ementa não informada"
        status = item.get("situacaoAtual") or "Situação não informada"
        link = f"{SENADO_API_BASE}/processo/{item.get('id')}" if item.get("id") else item.get("urlDocumento")
        lines.extend(("", f"**Projeto/matéria: {ident}** — {summary}", f"Situação: {status}"))
        if item.get("autoria"):
            lines.append(f"Autoria: {item['autoria']}")
        if link:
            lines.append(f"Fonte: {link}")
    return "\n".join(lines)


@senado_server.tool(name="detalhe_materia")
async def senado_detalhe_materia_atualizado(codigo: str) -> str:
    """Obtém detalhes do processo legislativo pelo ID do processo ou pela sigla/número/ano da matéria."""
    code = codigo.strip()
    match = re.fullmatch(r"([A-Z]{2,5})\s*(\d+)\s*/\s*(\d{4})", code, re.IGNORECASE)
    params: dict[str, object] = {}
    if match:
        params = {"sigla": match.group(1).upper(), "numero": match.group(2), "ano": int(match.group(3))}
        records = await senado_client._get(f"{SENADO_API_BASE}/processo", params)
        item = records[0] if isinstance(records, list) and records else None
        process_id = item.get("id") if isinstance(item, dict) else None
    else:
        process_id = int(code) if code.isdigit() else None
        item = None
    if process_id:
        item = await senado_client._get(f"{SENADO_API_BASE}/processo/{process_id}")
    if not isinstance(item, dict):
        return f"Matéria/processo '{codigo}' não encontrado no Senado."
    document = item.get("documento") if isinstance(item.get("documento"), dict) else {}
    content = item.get("conteudo") if isinstance(item.get("conteudo"), dict) else {}
    lines = [f"**{item.get('identificacao') or codigo}**"]
    if item.get("apelido"):
        lines.append(f"{item['apelido']}")
    lines.extend((f"Ementa: {content.get('ementa') or item.get('ementa') or '—'}",
                  f"Situação: {item.get('situacaoAtual') or '—'}",
                  f"Tramitando: {item.get('tramitando') or '—'}"))
    if item.get("dataSituacaoAtual"):
        lines.append(f"Atualizada em: {item['dataSituacaoAtual']}")
    if item.get("resumoAutoria"):
        lines.append(f"Autoria: {item['resumoAutoria']}")
    lines.append(f"Fonte: {SENADO_API_BASE}/processo/{item.get('id')}")
    if document.get("url"):
        lines.append(f"Documento: {document['url']}")
    return "\n".join(lines)


@mcp.tool
async def camara_consultar_gastos(consulta: str) -> str:
    """Busca despesas da Câmara. Exemplos: 'deputado 74646, janeiro de 2024' ou 'ID 74646 ano 2024 mês 1'."""
    id_match = re.search(r"(?:id|deputado)\D{0,16}(\d{4,})", consulta, re.IGNORECASE)
    if not id_match:
        id_match = re.search(r"\b(\d{5,})\b", consulta)
    if not id_match:
        return "Informe o ID numérico do deputado (por exemplo: deputado 74646)."
    deputado_id = int(id_match.group(1))
    year_match = re.search(r"\b(20\d{2})\b", consulta)
    month_match = re.search(r"(?:m[eê]s|mes|month)\s*(?:n[ºo.]?\s*)?(\d{1,2})\b", consulta, re.IGNORECASE)
    if not month_match:
        month_match = re.search(r"\b(\d{1,2})\s*/\s*20\d{2}\b", consulta)
    month_names = {
        "janeiro": 1, "fevereiro": 2, "março": 3, "marco": 3, "abril": 4,
        "maio": 5, "junho": 6, "julho": 7, "agosto": 8, "setembro": 9,
        "outubro": 10, "novembro": 11, "dezembro": 12,
    }
    named_month = next((number for name, number in month_names.items() if re.search(rf"\b{name}\b", consulta, re.IGNORECASE)), None)
    ano = int(year_match.group(1)) if year_match else None
    mes = int(month_match.group(1)) if month_match else named_month
    return await camara_tools.despesas_deputado(deputado_id=deputado_id, ano=ano, mes=mes)


camara_provider = next(
    provider for provider in mcp.providers
    if any(getattr(transform, "_prefix", None) == "camara" for transform in provider._transforms)
)
camara_server = camara_provider._inner.server
camara_server.remove_tool("buscar_proposicao")


@camara_server.tool(name="buscar_proposicao")
async def camara_buscar_proposicao_telegram(
    sigla_tipo: str | None = None,
    numero: int | None = None,
    ano: int | None = None,
    keywords: str | None = None,
    id_deputado_autor: int | None = None,
    pagina: int = 1,
) -> str:
    """Busca proposições na Câmara e retorna lista compacta para Telegram, com identificação e fonte oficial."""
    results = await camara_client.buscar_proposicoes(
        sigla_tipo=sigla_tipo, numero=numero, ano=ano, keywords=keywords,
        id_deputado_autor=id_deputado_autor, pagina=pagina,
    )
    if not results:
        return "Nenhuma proposição encontrada na Câmara para esses filtros."
    lines = [f"**Câmara — {len(results)} proposição(ões) legislativas**"]
    for item in results[:5]:
        ident = f"{item.sigla_tipo or '—'} {item.numero or '—'}/{item.ano or '—'}"
        lines.extend(("", f"**{ident}**", item.ementa or "Ementa não informada"))
        if item.situacao:
            lines.append(f"Situação: {item.situacao}")
        if item.data_apresentacao:
            lines.append(f"Apresentação: {item.data_apresentacao}")
        if item.uri or item.url_inteiro_teor:
            lines.append(f"Fonte: {item.uri or item.url_inteiro_teor}")
    return "\n".join(lines)


jurisprudencia_provider = next(
    provider for provider in mcp.providers
    if any(getattr(transform, "_prefix", None) == "jurisprudencia" for transform in provider._transforms)
)
jurisprudencia_server = jurisprudencia_provider._inner.server
for _tool_name in ("buscar_jurisprudencia_stf", "buscar_jurisprudencia_stj", "buscar_jurisprudencia_tst", "buscar_sumulas"):
    jurisprudencia_server.remove_tool(_tool_name)


@jurisprudencia_server.tool(name="buscar_jurisprudencia_stf")
async def jurisprudencia_stf_telegram(query: str, pagina: int = 1, tamanho: int = 10) -> str:
    """Busca acórdãos do STF; quando o serviço de pesquisa estiver indisponível, fornece o portal oficial sem declarar ausência de decisões."""
    try:
        await jurisprudencia_client._get(
            STF_API_BASE,
            {**STF_SEARCH_PARAMS, "queryString": query, "page": pagina, "pageSize": tamanho},
        )
    except Exception:
        return f"A busca automática do STF está indisponível no momento. Consulte o portal oficial: https://jurisprudencia.stf.jus.br/\nA consulta não confirmou ausência de decisões."
    return await jurisprudencia_tools.buscar_jurisprudencia_stf(query, pagina, tamanho)


@jurisprudencia_server.tool(name="buscar_jurisprudencia_stj")
async def jurisprudencia_stj_telegram(query: str, pagina: int = 1, tamanho: int = 10) -> str:
    """Busca acórdãos do STJ; quando o serviço de pesquisa estiver indisponível, fornece o portal oficial sem declarar ausência de decisões."""
    params = {
        **STJ_SEARCH_PARAMS, "livre": query, "b": "ACOR", "p": "true", "tp": "T",
        "l": str(tamanho), "i": str((pagina - 1) * tamanho + 1), "tipo_visualizacao": "RESUMO",
    }
    try:
        await jurisprudencia_client._get(STJ_API_BASE, params)
    except Exception:
        return f"A busca automática do STJ está indisponível no momento. Consulte o portal oficial: https://scon.stj.jus.br/SCON/\nA consulta não confirmou ausência de decisões."
    return await jurisprudencia_tools.buscar_jurisprudencia_stj(query, pagina, tamanho)


_tst_backend_base = None


def _tst_result_excerpt(result: dict, query: str, max_chars: int = 300) -> str:
    raw = result.get("txtEmentaHighlight") or result.get("ementa") or result.get("ementaHtml")
    text = html.unescape(re.sub(r"<[^>]*>", " ", raw or ""))
    text = re.sub(r"\s+", " ", text).strip()
    lowered = text.casefold()
    terms = [query.strip().strip('"\'').casefold()]
    terms.extend(term.casefold() for term in re.findall(r"[\wÀ-ÿ]{4,}", query))
    position = next((lowered.find(term) for term in terms if term and lowered.find(term) >= 0), 0)
    start = max(0, position - 100)
    excerpt = text[start:start + max_chars]
    if start:
        excerpt = "…" + excerpt
    if start + max_chars < len(text):
        excerpt += "…"
    return excerpt


@jurisprudencia_server.tool(name="buscar_jurisprudencia_tst")
async def jurisprudencia_tst_telegram(query: str, pagina: int = 1, tamanho: int = 10) -> str:
    """Pesquisa acórdãos do TST pela API usada no portal oficial e entrega resumo compacto."""
    global _tst_backend_base
    try:
        if pagina < 1:
            return "pagina deve ser maior ou igual a 1."
        page_size = min(max(tamanho, 1), 20)
        if not _tst_backend_base:
            config = await http_get("https://jurisprudencia.tst.jus.br/config.json")
            base_url = str(config.get("base_url") or "").rstrip("/")
            parsed = urlsplit(base_url)
            if parsed.scheme != "https" or parsed.hostname not in {"jurisprudencia-backend.tst.jus.br", "jurisprudencia-backend2.tst.jus.br"}:
                raise ValueError("O portal do TST publicou um host de API não reconhecido.")
            _tst_backend_base = base_url

        start = (pagina - 1) * page_size + 1
        payload = {
            "ou": "", "e": "", "termoExato": "", "naoContem": "",
            "ementa": query, "dispositivo": "",
            "numeracaoUnica": {"numero": "", "ano": "", "digito": "", "orgao": "5", "tribunal": "", "vara": ""},
            "orgaosJudicantes": [], "ministros": [], "convocados": [], "classesProcessuais": [],
            "codigosClassesPrecedentes": [], "indicadores": [], "assuntos": [],
            "tipos": ["ACORDAO"], "orgao": "TST",
            "publicacaoInicial": None, "publicacaoFinal": None,
            "julgamentoInicial": None, "julgamentoFinal": None, "ordenacao": "data",
        }
        data = await http_post(
            f"{_tst_backend_base}/rest/pesquisa-textual/{start}/{page_size}",
            json_body=payload, params={"a": str(time.time_ns())},
        )
    except Exception:
        _tst_backend_base = None
        return "A pesquisa do TST está temporariamente indisponível. Consulte a [jurisprudência oficial](https://jurisprudencia.tst.jus.br/)."

    records = data.get("registros", []) if isinstance(data, dict) else []
    total = data.get("totalRegistros", 0) if isinstance(data, dict) else 0
    if not records:
        return f"Nenhum acórdão retornado pelo TST para “{query}”. Fonte: https://jurisprudencia.tst.jus.br/"

    lines = [f"**TST · {query}** · {total:,} resultado(s)".replace(",", ".")]
    for index, item in enumerate(records[:5], start=start):
        result = item.get("registro", {}) if isinstance(item, dict) else {}
        number = result.get("numFormatado") or result.get("numero") or "Processo não informado"
        number = re.sub(r"^([A-Z]+)-\1\s+-", r"\1 -", str(number))
        date_value = result.get("dtaJulgamento") or result.get("dtaPublicacao") or "data não informada"
        organ = (result.get("orgaoJudicante") or {}).get("descricao") or "TST"
        relator = result.get("nomRelator") or "não informado"
        ementa = _tst_result_excerpt(result, query)
        lines.append(f"• **{number}** · {date_value}\n  {organ} · Rel. {relator}\n  {ementa}")
    if total > start + len(records) - 1:
        lines.append(f"Página {pagina} · use pagina={pagina + 1} para continuar.")
    lines.append("Fonte: https://jurisprudencia.tst.jus.br/")
    return "\n".join(lines)


@jurisprudencia_server.tool(name="buscar_sumulas")
async def jurisprudencia_sumulas_telegram(tribunal: str = "stf", query: str | None = None) -> str:
    """Busca súmulas; em indisponibilidade do serviço, aponta a pesquisa oficial e não afirma que não há resultados."""
    params: dict[str, str] = {
        "base": "sumulas", "pesquisa_inteiro_teor": "false", "sinonimo": "true", "plural": "true",
    }
    if query:
        params["queryString"] = query
    try:
        await jurisprudencia_client._get(STF_API_BASE, params)
    except Exception:
        return f"A busca automática de súmulas está indisponível. Consulte o portal oficial do STF: https://jurisprudencia.stf.jus.br/\nA consulta não confirmou ausência de súmulas."
    return await jurisprudencia_tools.buscar_sumulas(tribunal, query)


def _pix_month_filters(ano: int | None, mes: int | None) -> list[str]:
    if ano is not None and not 2020 <= ano <= datetime.now().year:
        raise ValueError("ano deve estar entre 2020 e o ano atual")
    if mes is not None and not 1 <= mes <= 12:
        raise ValueError("mes deve estar entre 1 e 12")
    if (ano is None) != (mes is None):
        raise ValueError("informe ano e mes juntos; a API do BCB consulta uma base mensal")
    if ano is not None and mes is not None:
        return [f"AnoMes eq {ano}{mes:02d}"]
    return []


def _odata_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _pix_query(
    endpoint: str,
    alias: str,
    database: str,
    filters: list[str],
    orderby: str,
    top: int,
    select: tuple[str, ...],
) -> list[dict]:
    params = [(alias, _odata_string(database)), ("$format", "json")]
    if filters:
        params.append(("$filter", " and ".join(filters)))
    params.extend((("$select", ",".join(select)), ("$orderby", orderby), ("$top", str(top))))
    url = _PIX_ODATA + endpoint + "?" + urlencode(params, safe="$@", quote_via=quote)
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "Hermes-Agent/1.0"})
    try:
        with urlopen(request, timeout=45) as response:
            data = json.load(response)
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"O Banco Central não respondeu à consulta Pix: {exc}") from exc
    return data.get("value", [])


def _pix_top(top: int, maximum: int) -> int:
    if top < 1:
        raise ValueError("top deve ser maior que zero")
    return min(top, maximum)


def _pix_filter_date(filters: list[str], ano: int | None, mes: int | None) -> None:
    filters.extend(_pix_month_filters(ano, mes))


def _pix_recent_months(count: int) -> list[str]:
    year, month = datetime.now().year, datetime.now().month
    periods = []
    for _ in range(count):
        periods.append(f"{year}{month:02d}")
        month -= 1
        if month == 0:
            year -= 1
            month = 12
    return periods


def _pix_markdown(value: object) -> str:
    return str(value if value is not None else "—").replace("|", "\\|").replace("\n", " ")


def _pix_money(value: object) -> str:
    if value is None:
        return "—"
    return "R$ " + f"{Decimal(str(value)):,.2f}".replace(",", "\0").replace(".", ",").replace("\0", ".")


def _pix_integer(value: object) -> str:
    if value is None:
        return "—"
    return f"{int(Decimal(str(value))):,}".replace(",", ".")


def _pix_period(value: object) -> str:
    text = str(value or "")
    return f"{text[:4]}-{text[4:6]}" if len(text) == 6 else _pix_markdown(value)


def _pix_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    return "| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in headers) + " |\n" + "\n".join(
        "| " + " | ".join(row) + " |" for row in rows
    )


@mcp.tool
def pix_transacoes_por_municipio(
    municipio: str | None = None,
    estado: str | None = None,
    regiao: str | None = None,
    ano: int | None = None,
    mes: int | None = None,
    top: int = 20,
) -> str:
    """Consulta totais mensais do Pix por município, estado ou região.

    Inclui valores e quantidades pagas/recebidas por PF e PJ e contagem agregada
    de pessoas; não contém transações individuais nem identifica usuários.
    Município aceita nome parcial ou código IBGE; estado aceita UF, código IBGE
    ou nome; região aceita sigla ou nome. Informe ano e mes juntos para um
    período específico; omitindo ambos, consulta o mês mais recente disponível.
    top é limitado a 100 registros.
    """
    limit = _pix_top(top, 100)
    filters: list[str] = []
    _pix_filter_date(filters, ano, mes)
    if municipio:
        if municipio.isdigit():
            filters.append(f"Municipio_Ibge eq {int(municipio)}")
        else:
            filters.append(f"contains(Municipio,{_odata_string(municipio.upper())})")
    if estado:
        state = estado.strip().upper()
        if state in _UF_IBGE:
            filters.append(f"Estado_Ibge eq {_UF_IBGE[state]}")
        elif state.isdigit():
            filters.append(f"Estado_Ibge eq {int(state)}")
        else:
            filters.append(f"Estado eq {_odata_string(state)}")
    if regiao:
        region = regiao.strip().upper()
        if region in _REGION_SIGLAS:
            filters.append(f"Sigla_Regiao eq {_odata_string(region)}")
        else:
            filters.append(f"Regiao eq {_odata_string(region)}")
    select = (
        "AnoMes", "Municipio", "Estado", "Sigla_Regiao", "Regiao", "VL_PagadorPF", "QT_PagadorPF",
        "VL_PagadorPJ", "QT_PagadorPJ", "VL_RecebedorPF", "QT_RecebedorPF", "VL_RecebedorPJ",
        "QT_RecebedorPJ", "QT_PES_PagadorPF", "QT_PES_PagadorPJ", "QT_PES_RecebedorPF",
        "QT_PES_RecebedorPJ",
    )
    periods = [f"{ano}{mes:02d}"] if ano is not None else _pix_recent_months(6)
    records = []
    for period in periods:
        records = _pix_query(
            "TransacoesPixPorMunicipio(DataBase=@DataBase)", "@DataBase", period, filters,
            "AnoMes desc,VL_PagadorPF desc", limit, select,
        )
        if records:
            break
    if not records:
        return "O Banco Central não retornou registros para o período e os filtros informados."
    rows = [
        (
            _pix_period(row.get("AnoMes")), _pix_markdown(row.get("Municipio")),
            _pix_markdown(row.get("Estado")), _pix_markdown(row.get("Sigla_Regiao")),
            f"{_pix_money(row.get('VL_PagadorPF'))} / {_pix_integer(row.get('QT_PagadorPF'))}",
            f"{_pix_money(row.get('VL_PagadorPJ'))} / {_pix_integer(row.get('QT_PagadorPJ'))}",
            f"{_pix_money(row.get('VL_RecebedorPF'))} / {_pix_integer(row.get('QT_RecebedorPF'))}",
            f"{_pix_money(row.get('VL_RecebedorPJ'))} / {_pix_integer(row.get('QT_RecebedorPJ'))}",
            f"{_pix_integer(row.get('QT_PES_PagadorPF'))} / {_pix_integer(row.get('QT_PES_PagadorPJ'))}",
            f"{_pix_integer(row.get('QT_PES_RecebedorPF'))} / {_pix_integer(row.get('QT_PES_RecebedorPJ'))}",
        )
        for row in records
    ]
    body = _pix_table(
        ("Mês", "Município", "Estado", "Região", "Pagador PF R$ / qtd", "Pagador PJ R$ / qtd",
         "Recebedor PF R$ / qtd", "Recebedor PJ R$ / qtd", "Pessoas pagadoras PF / PJ",
         "Pessoas recebedoras PF / PJ"), rows,
    )
    return f"Pix por município — fonte: Banco Central do Brasil, Dados Abertos do Pix ({_PIX_ODATA}); valores mensais em R$.\n\n{body}"


@mcp.tool
def pix_estatisticas_nacionais(
    ano: int | None = None,
    mes: int | None = None,
    pagador: str | None = None,
    recebedor: str | None = None,
    regiao_pagador: str | None = None,
    regiao_recebedor: str | None = None,
    faixa_etaria_pagador: str | None = None,
    faixa_etaria_recebedor: str | None = None,
    forma_iniciacao: str | None = None,
    finalidade: str | None = None,
    natureza: str | None = None,
    top: int = 20,
) -> str:
    """Consulta estatísticas nacionais agregadas do Pix por perfil e finalidade.

    pagador/recebedor aceitam PF ou PJ. Os outros filtros correspondem às
    dimensões publicadas pelo BCB. Valores agregados, sem dados individuais.
    Informe ano e mes juntos para um período específico; omitindo ambos,
    consulta o mês mais recente disponível. top é limitado a 100 registros.
    """
    limit = _pix_top(top, 100)
    filters: list[str] = []
    _pix_filter_date(filters, ano, mes)
    dimensions = (
        ("pagador", "PAG_PFPJ", True), ("recebedor", "REC_PFPJ", True),
        ("regiao_pagador", "PAG_REGIAO", False), ("regiao_recebedor", "REC_REGIAO", False),
        ("faixa_etaria_pagador", "PAG_IDADE", False), ("faixa_etaria_recebedor", "REC_IDADE", False),
        ("forma_iniciacao", "FORMAINICIACAO", False), ("finalidade", "FINALIDADE", False),
        ("natureza", "NATUREZA", False),
    )
    values = locals()
    for argument, field, uppercase in dimensions:
        value = values[argument]
        if value:
            normalized = value.strip().upper() if uppercase else value.strip()
            if uppercase and normalized not in {"PF", "PJ"}:
                raise ValueError(f"{argument} aceita somente PF ou PJ")
            filters.append(f"{field} eq {_odata_string(normalized)}")
    periods = [f"{ano}{mes:02d}"] if ano is not None else _pix_recent_months(6)
    records = []
    for period in periods:
        records = _pix_query(
            "EstatisticasTransacoesPix(Database=@Database)", "@Database", period, filters,
            "AnoMes desc,VALOR desc", limit, _PIX_SELECT,
        )
        if records:
            break
    if not records:
        return "O Banco Central não retornou registros para o período e os filtros informados."
    rows = [
        (
            _pix_period(row.get("AnoMes")), _pix_markdown(row.get("PAG_PFPJ")),
            _pix_markdown(row.get("REC_PFPJ")), _pix_markdown(row.get("PAG_REGIAO")),
            _pix_markdown(row.get("REC_REGIAO")), _pix_markdown(row.get("PAG_IDADE")),
            _pix_markdown(row.get("REC_IDADE")), _pix_markdown(row.get("FORMAINICIACAO")),
            _pix_markdown(row.get("NATUREZA")), _pix_markdown(row.get("FINALIDADE")),
            _pix_money(row.get("VALOR")), _pix_integer(row.get("QUANTIDADE")),
        )
        for row in records
    ]
    body = _pix_table(
        ("Mês", "Pagador", "Recebedor", "Região pagador", "Região recebedor", "Idade pagador",
         "Idade recebedor", "Iniciação", "Natureza", "Finalidade", "Valor", "Quantidade"), rows,
    )
    return f"Estatísticas agregadas do Pix — fonte: Banco Central do Brasil, Dados Abertos do Pix ({_PIX_ODATA}); valores em R$.\n\n{body}"


@mcp.tool
def pix_contestacoes_fraudes_med(
    ano: int | None = None,
    mes: int | None = None,
    top: int = 12,
) -> str:
    """Consulta contestações e indicadores mensais do MED publicados pelo BCB.

    Inclui quantidades contestadas, aceitas/rejeitadas, devoluções integrais e
    parciais e valor residual não devolvido. A fonte trata de suspeitas e casos
    no MED, não de uma lista de fraudes confirmadas. Informe ano e mes juntos
    para um período; sem data, consulta o mês mais recente disponível. top é
    limitado a 60 registros, mas o BCB pode publicar menos.
    """
    limit = _pix_top(top, 60)
    filters: list[str] = []
    _pix_filter_date(filters, ano, mes)
    records = []
    if ano is not None:
        records = _pix_query(
            "EstatisticasFraudesPix(Database=@Database)", "@Database", f"{ano}{mes:02d}",
            filters, "AnoMes desc", 1, _MED_SELECT,
        )
    else:
        for period in _pix_recent_months(6):
            month_records = _pix_query(
                "EstatisticasFraudesPix(Database=@Database)", "@Database", period, [],
                "AnoMes desc", limit, _MED_SELECT,
            )
            if month_records:
                records = month_records[:limit]
                break
    if not records:
        return "O Banco Central não retornou registros do MED para os meses consultados."
    rows = [
        (
            _pix_period(row.get("AnoMes")), _pix_integer(row.get("QtdePixcontestados")),
            _pix_integer(row.get("Qtdecontestacoesaceitas")), _pix_integer(row.get("Qtdecontestacoesrejeitadas")),
            _pix_money(row.get("ValorPixcontestadosaceitos")),
            _pix_integer(row.get("QuantidadedevolvidaintegralmentepormeiodoMED")),
            _pix_money(row.get("ValorPixdevolvidosintegralmente")),
            _pix_integer(row.get("QuantidadedevolvidaparcialmentepormeiodoMED")),
            _pix_money(row.get("ValorPixdevolvidosparcialmente")),
            _pix_money(row.get("ValorPixresidualnaodevolvido")),
            _pix_markdown(row.get("PercentualdeDevolucao")),
        )
        for row in records
    ]
    body = _pix_table(
        ("Mês", "Pix contestados", "Aceitas", "Rejeitadas", "Valor contestado aceito",
         "Devoluções integrais", "Valor integral", "Devoluções parciais", "Valor parcial",
         "Residual não devolvido", "% devolução"), rows,
    )
    return f"Contestações e indicadores MED — fonte: Banco Central do Brasil, Dados Abertos do Pix ({_PIX_ODATA}); valores em R$.\n\n{body}"


# DivulgaCand is currently returning HTTP 403 from the MCP runtime. Keep result
# queries on the TSE's public results CDN, whose active config publishes the
# election/cycle IDs and unified JSON files. The pinned upstream client still
# calls the retired `dados-simplificados/*-r.json` route for aggregate results.
_TSE_CONFIG: dict | None = None
_TSE_CONFIG_LOADED_AT = 0.0
_TSE_CONFIG_LOCK = asyncio.Lock()
_TSE_CANDIDATE_LOCK = asyncio.Lock()

_TSE_CARGO_ALIASES = {
    "presidente": "presidente", "presidencia": "presidente", "presidente da republica": "presidente",
    "vice presidente": "vice_presidente", "vice presidencia": "vice_presidente",
    "governador": "governador", "governadora": "governador", "governo estadual": "governador",
    "vice governador": "vice_governador", "vice governadora": "vice_governador",
    "senador": "senador", "senadora": "senador", "senado": "senador",
    "deputado federal": "deputado_federal", "deputada federal": "deputado_federal",
    "deputado estadual": "deputado_estadual", "deputada estadual": "deputado_estadual",
    "deputado distrital": "deputado_distrital", "deputada distrital": "deputado_distrital",
    "prefeito": "prefeito", "prefeita": "prefeito", "prefeitura": "prefeito",
    "vice prefeito": "vice_prefeito", "vice prefeita": "vice_prefeito",
    "vereador": "vereador", "vereadora": "vereador", "camara municipal": "vereador",
}


def _tse_normalize_cargo(cargo: str) -> str:
    normalized = unicodedata.normalize("NFKD", cargo).encode("ascii", "ignore").decode().lower()
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized).strip()
    if normalized in _TSE_CARGO_ALIASES:
        return _TSE_CARGO_ALIASES[normalized]
    return tse_client._resolve_cargo(normalized)


async def _tse_election_config() -> dict:
    global _TSE_CONFIG, _TSE_CONFIG_LOADED_AT
    now = asyncio.get_running_loop().time()
    if _TSE_CONFIG is None or now - _TSE_CONFIG_LOADED_AT > 600:
        async with _TSE_CONFIG_LOCK:
            now = asyncio.get_running_loop().time()
            if _TSE_CONFIG is None or now - _TSE_CONFIG_LOADED_AT > 600:
                payload = await tse_client._get(f"{RESULTADOS_CDN_BASE}/comum/config/ele-c.json")
                if isinstance(payload, dict):
                    _TSE_CONFIG = payload
                    _TSE_CONFIG_LOADED_AT = now
    return _TSE_CONFIG or {}


async def _tse_resolve_result_path(ano: int, cargo: str, regiao: str, turno: int) -> tuple[str, str, str, str] | None:
    cargo_code = tse_client._resolve_cargo(_tse_normalize_cargo(cargo))
    config = await _tse_election_config()
    for pleito in config.get("pl", []):
        cycle = str(pleito.get("c") or "")
        if cycle != f"ele{ano}":
            continue
        for election in pleito.get("e", []):
            for area in election.get("abr", []):
                if not any(str(position.get("cd", "")).zfill(4) == cargo_code for position in area.get("cp", [])):
                    continue
                election_turn = int(election.get("t") or 1)
                election_id = election.get("cd") if election_turn == turno else None
                if turno == 2 and election_turn == 1:
                    election_id = election.get("cdt2") or None
                if election_id:
                    padded = str(election_id).zfill(6)
                    return cycle, str(election_id), padded, cargo_code

    for (mapped_year, mapped_turn, mapped_cargo), value in ELEICOES_CDN.items():
        if (mapped_year, mapped_turn, mapped_cargo) == (ano, turno, cargo_code):
            cycle, padded, election_id = value
            return cycle, election_id, padded, cargo_code
    return None


def _tse_result_url(path: tuple[str, str, str, str], region: str) -> str:
    cycle, election_id, padded, cargo_code = path
    region = region.lower().strip()
    return f"{RESULTADOS_CDN_BASE}/{cycle}/{election_id}/dados/{region}/{region}-c{cargo_code}-e{padded}-u.json"


def _tse_read_president_history_2022(turno: int) -> str:
    archive_url = (
        "https://cdn.tse.jus.br/estatistica/sead/eleicoes/eleicoes2022/"
        f"Historico_Totalizacao_Presidente_BR_{turno}T_2022.zip"
    )
    request = Request(archive_url, headers={"User-Agent": "Hermes-Agent/1.0", "Accept": "application/zip"})
    with urlopen(request, timeout=45) as response:
        length = int(response.headers.get("Content-Length") or 0)
        if length > 50_000_000:
            raise ValueError("O arquivo histórico do TSE excede o limite de leitura local.")
        payload = response.read(50_000_001)
    if len(payload) > 50_000_000:
        raise ValueError("O arquivo histórico do TSE excede o limite de leitura local.")
    with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
        csv_name = next((name for name in bundle.namelist() if name.lower().endswith(".csv")), None)
        if not csv_name:
            raise ValueError("O arquivo histórico do TSE não contém CSV.")
        with bundle.open(csv_name) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="latin-1", newline=""), delimiter=";")
            final_row = None
            for final_row in reader:
                pass
    if not final_row:
        raise ValueError("O arquivo histórico do TSE está vazio.")

    row = {str(key or "").strip(): str(value or "").strip() for key, value in final_row.items()}
    def integer(field: str) -> int | None:
        value = row.get(field, "")
        return int(value) if value.isdigit() else None

    candidate_names = {
        "LULA": "LUIZ INÁCIO LULA DA SILVA", "JAIR_BOLSONARO": "JAIR MESSIAS BOLSONARO",
        "CIRO_GOMES": "CIRO GOMES", "SIMONE_TEBET": "SIMONE TEBET",
        "PADRE_KELMON": "PADRE KELMON", "VERA": "VERA LÚCIA",
        "SOFIA_MANZANO": "SOFIA MANZANO", "CONSTITUINTE_EYMAEL": "CONSTITUINTE EYMAEL",
        "FELIPE_DAVILA": "FELIPE D’AVILA", "SORAYA_THRONICKE": "SORAYA THRONICKE",
        "LEO_PERICLES": "LEO PÉRICLES",
    }
    votes = []
    for field, value in row.items():
        suffix = "_QT_VOTOS_TOT_ACUMULADO"
        if not field.endswith(suffix) or field in {"QT_VOTOS_CONCORRENTES_ACUMULADO", "BRANCO_QT_VOTOS_TOT_ACUMULADO", "NULO_QT_VOTOS_TOT_ACUMULADO"}:
            continue
        token = field[:-len(suffix)]
        count = int(value) if value.isdigit() else None
        if count is None:
            continue
        percent_value = row.get(f"{token}_PE_VOTOS_TOT_ACUMULADO", "").replace(",", ".")
        percent = float(percent_value) * 100 if percent_value else None
        votes.append((count, candidate_names.get(token, token.replace("_", " ")), percent))
    votes.sort(reverse=True)
    if not votes:
        raise ValueError("O arquivo histórico do TSE não contém votos presidenciais reconhecíveis.")
    sections_pct_raw = row.get("PE_SECOES_TOT_ACUMULADO", "").replace(",", ".")
    sections_pct = float(sections_pct_raw) * 100 if sections_pct_raw else None
    eligible = integer("QT_APTOS_TOT_ACUMULADO")
    turnout = integer("QT_VOTOS_TOTAL_ACUMULADO")
    lines = [f"**Resultado nacional — Presidente 2022 (turno {turno})**"]
    if sections_pct is not None:
        lines.append(f"Apuração: {sections_pct:.2f}% das seções".replace(".", ","))
    if eligible is not None:
        lines.append(f"Eleitorado: {tse_tools.format_number_br(eligible, 0)}")
    if turnout is not None:
        lines.append(f"Comparecimento: {tse_tools.format_number_br(turnout, 0)}")
    if eligible is not None and turnout is not None:
        lines.append(f"Abstenções: {tse_tools.format_number_br(eligible - turnout, 0)}")
    lines.append("")
    for rank, (count, name, percent) in enumerate(votes, 1):
        suffix = f" ({percent:.2f}%)".replace(".", ",") if percent is not None else ""
        lines.append(f"{rank}. **{name}** — {tse_tools.format_number_br(count, 0)} votos{suffix}")
    lines.append(f"Fonte: [Dados Abertos do TSE — resultados 2022](https://dadosabertos.tse.jus.br/dataset/resultados-2022) · [arquivo de totalização]({archive_url})")
    return "\n".join(lines)


async def _tse_historic_results_notice(ano: int, scope: str) -> str:
    return (
        f"A divulgação em tempo real do TSE não mantém o arquivo de {ano} para essa abrangência. "
        f"O arquivo histórico oficial está no conjunto Resultados — {ano}; não consegui totalizar {scope} nesta consulta. "
        f"Fonte: [Dados Abertos do TSE](https://dadosabertos.tse.jus.br/dataset/resultados-{ano})"
    )


async def _tse_resultado_regiao(ano: int, cargo: str, uf: str, turno: int = 1):
    cargo = _tse_normalize_cargo(cargo)
    if ano == 2022:
        return None, None
    if ano == 2024 and cargo in {"prefeito", "vereador"}:
        return None, None
    path = await _tse_resolve_result_path(ano, cargo, uf, turno)
    if path is None:
        return None, None
    url = _tse_result_url(path, uf)
    try:
        data = await tse_client._get(url)
    except Exception:
        return None, url
    if not isinstance(data, dict):
        return None, url
    if "carg" in data:
        return tse_client._parse_resultado_unificado(data), url
    if "cand" in data:
        return tse_client._parse_resultado_regiao(data), url
    return None, url


async def _tse_resultado_municipio(ano: int, cargo: str, uf: str, codigo_tse: str, turno: int = 1):
    if ano == 2022:
        return None, "https://dadosabertos.tse.jus.br/dataset/resultados-2022"
    path = await _tse_resolve_result_path(ano, cargo, uf, turno)
    if path is None:
        return None, None
    cycle, election_id, padded, cargo_code = path
    code = str(codigo_tse).zfill(5)
    base = f"{RESULTADOS_CDN_BASE}/{cycle}/{election_id}/dados/{uf.lower()}/{uf.lower()}{code}-c{cargo_code}-e{padded}"
    suffix = "v" if ano == 2022 else "u"
    url = f"{base}-{suffix}.json"
    try:
        data = await tse_client._get(url)
    except Exception:
        return None, url
    if not isinstance(data, dict):
        return None, url
    if suffix == "u" and "carg" in data:
        return tse_client._parse_resultado_unificado(data), url
    if suffix == "v":
        result = tse_client._parse_resultado_votos(data)
        if result is not None:
            await tse_client._enrich_candidate_names(result, ano, cargo, uf, turno)
        return result, url
    return None, url


async def _tse_municipality_uf(ano: int, codigo_tse: int) -> str | None:
    config = await _tse_election_config()
    years = [ano] if ano == 2024 else [ano, 2024]
    for year in years:
        for pleito in config.get("pl", []):
            cycle = str(pleito.get("c") or "")
            if cycle != f"ele{year}":
                continue
            for election in pleito.get("e", []):
                election_id = str(election.get("cd") or "").zfill(6)
                if not election_id.strip("0"):
                    continue
                url = f"{RESULTADOS_CDN_BASE}/{cycle}/{int(election_id)}/config/mun-e{election_id}-cm.json"
                try:
                    payload = await tse_client._get(url)
                except Exception:
                    continue
                for state in (payload.get("abr", []) if isinstance(payload, dict) else []):
                    if any(str(municipio.get("cd", "")).lstrip("0") == str(codigo_tse).lstrip("0") for municipio in state.get("mu", [])):
                        return str(state.get("cd", "")).lower()
    return None


def _tse_download_candidate_zip(ano: int) -> str:
    url = f"https://cdn.tse.jus.br/estatistica/sead/odsele/consulta_cand/consulta_cand_{ano}.zip"
    cache_path = Path(tempfile.gettempdir()) / f"tse-consulta-cand-{ano}.zip"
    cache_ttl = 600 if ano == 2026 else 86400
    if cache_path.is_file() and time.time() - cache_path.stat().st_mtime < cache_ttl and zipfile.is_zipfile(cache_path):
        return str(cache_path)
    request = Request(url, headers={"User-Agent": "Hermes-Agent/1.0", "Accept": "application/zip"})
    temp_path = None
    try:
        with urlopen(request, timeout=90) as response:
            content_length = int(response.headers.get("Content-Length") or 0)
            if content_length > 100_000_000:
                raise ValueError("O arquivo oficial de candidaturas excede o limite local de 100 MB.")
            with tempfile.NamedTemporaryFile(prefix=f"tse-cand-{ano}-", suffix=".zip", dir=tempfile.gettempdir(), delete=False) as temp_file:
                temp_path = temp_file.name
                shutil.copyfileobj(response, temp_file)
        if not zipfile.is_zipfile(temp_path):
            raise ValueError("O TSE não retornou um ZIP de candidaturas válido.")
        os.replace(temp_path, cache_path)
        return str(cache_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


async def _tse_candidate_archive(ano: int) -> str:
    if ano not in {2022, 2024, 2026}:
        raise ValueError(f"O fallback de candidaturas está disponível para 2022, 2024 e 2026; consulte o catálogo oficial para {ano}.")
    async with _TSE_CANDIDATE_LOCK:
        return await asyncio.to_thread(_tse_download_candidate_zip, ano)


async def _tse_candidate_codes(ano: int, election_id: int) -> set[str]:
    config = await _tse_election_config()
    codes = set()
    for pleito in config.get("pl", []):
        if str(pleito.get("c", "")) != f"ele{ano}":
            continue
        for election in pleito.get("e", []):
            if str(election.get("sqele", "")) == str(election_id) or str(election.get("cd", "")) == str(election_id):
                if election.get("cd"):
                    codes.add(str(election["cd"]))
                if election.get("cdt2"):
                    codes.add(str(election["cdt2"]))
    return codes


def _tse_read_candidate_rows(
    archive: str, ano: int, cargo: int, unidade: str | None,
    election_codes: set[str], candidate_id: int | None, cap: int = 500,
) -> tuple[list[dict[str, str]], int]:
    records: dict[str, dict[str, str]] = {}
    total = 0
    with zipfile.ZipFile(archive) as bundle:
        members = [name for name in bundle.namelist() if name.lower().endswith(".csv") and f"consulta_cand_{ano}_" in name.lower()]
        if unidade and unidade.upper() == "BR":
            selected = [name for name in members if name.upper().endswith("_BR.CSV")]
            members = selected or members
        elif unidade and not unidade.isdigit():
            selected = [name for name in members if name.upper().endswith(f"_{unidade.upper()}.CSV")]
            members = selected or members
        for member in members:
            with bundle.open(member) as source:
                reader = csv.DictReader(io.TextIOWrapper(source, encoding="latin-1", newline=""), delimiter=";")
                for raw in reader:
                    if raw.get("ANO_ELEICAO") != str(ano) or (cargo and raw.get("CD_CARGO") != str(cargo)):
                        continue
                    if unidade:
                        electoral_unit = (raw.get("SG_UE") or "").strip().upper()
                        if unidade.isdigit():
                            if electoral_unit.zfill(5) != unidade.zfill(5):
                                continue
                        elif electoral_unit != unidade.upper():
                            continue
                    if election_codes and str(raw.get("CD_ELEICAO") or "") not in election_codes:
                        continue
                    identifier = str(raw.get("SQ_CANDIDATO") or "").strip()
                    if candidate_id is not None and identifier != str(candidate_id):
                        continue
                    if not identifier:
                        continue
                    row = {key: str(raw.get(key) or "").strip() for key in (
                        "SQ_CANDIDATO", "NM_CANDIDATO", "NM_URNA_CANDIDATO", "NR_CANDIDATO",
                        "DS_CARGO", "SG_UF", "SG_UE", "NM_UE", "SG_PARTIDO",
                        "DS_SITUACAO_CANDIDATURA", "DS_SIT_TOT_TURNO", "DS_GRAU_INSTRUCAO",
                        "DS_OCUPACAO", "DS_GENERO", "DS_COR_RACA", "NR_TURNO",
                    )}
                    previous = records.get(identifier)
                    if previous is None:
                        total += 1
                    if previous is None or int(row.get("NR_TURNO") or 0) > int(previous.get("NR_TURNO") or 0):
                        if previous is not None or len(records) < cap or candidate_id is not None:
                            records[identifier] = row
                    if candidate_id is not None and records:
                        return list(records.values()), total
    return list(records.values()), total


async def _tse_candidate_query(
    ano: int, municipio: int, eleicao_id: int, cargo: int, candidato_id: int | None = None,
) -> tuple[list[dict[str, str]], int]:
    archive = await _tse_candidate_archive(ano)
    unidade = None
    if candidato_id is None:
        if cargo in {1, 2}:
            unidade = "BR"
        elif cargo in {11, 12, 13}:
            unidade = str(municipio).zfill(5)
        else:
            unidade = await _tse_municipality_uf(ano, municipio)
            if unidade is None:
                raise ValueError(f"Não consegui mapear o código TSE {municipio} para uma UF; informe um município válido.")
    election_codes = await _tse_candidate_codes(ano, eleicao_id)
    return await asyncio.to_thread(
        _tse_read_candidate_rows, archive, ano, cargo, unidade, election_codes, candidato_id,
    )


def _tse_source_line(url: str | None) -> str:
    return f"\n\nFonte: [Tribunal Superior Eleitoral]({url})" if url else "\n\nFonte: [Portal de Dados Abertos do TSE](https://dadosabertos.tse.jus.br/)"


def _tse_result_text(title: str, result, source: str | None, limit: int = 25) -> str:
    if result is None or not result.candidatos:
        return f"O TSE não forneceu um arquivo de resultado para estes filtros; isso não confirma ausência de registros.{_tse_source_line(source)}"
    lines = [f"**{title}**"]
    if result.pct_apurado is not None:
        lines.append(f"Apuração: {result.pct_apurado}% das seções")
    if result.total_eleitores is not None:
        lines.append(f"Eleitorado: {tse_tools.format_number_br(result.total_eleitores, 0)}")
    if result.total_comparecimento is not None:
        lines.append(f"Comparecimento: {tse_tools.format_number_br(result.total_comparecimento, 0)}")
    if result.total_abstencoes is not None:
        lines.append(f"Abstenções: {tse_tools.format_number_br(result.total_abstencoes, 0)}")
    lines.append("")
    for rank, candidate in enumerate(result.candidatos[:limit], start=1):
        name = candidate.nome or f"Candidato {candidate.numero or '—'}"
        votes = tse_tools.format_number_br(candidate.votos, 0) if candidate.votos is not None else "—"
        percent = f" ({candidate.percentual}%)" if candidate.percentual else ""
        party = f" · {candidate.coligacao}" if candidate.coligacao else ""
        situation = f" · {candidate.situacao}" if candidate.situacao else ""
        lines.append(f"{rank}. **{name}** — {votes} votos{percent}{party}{situation}")
    if len(result.candidatos) > limit:
        lines.append(f"Exibindo {limit} de {len(result.candidatos)} candidaturas.")
    return "\n".join(lines) + _tse_source_line(source)


tse_provider = next(
    provider for provider in mcp.providers
    if any(getattr(transform, "_prefix", None) == "tse" for transform in provider._transforms)
)
tse_server = tse_provider._inner.server
for tool_name in (
    "anos_eleitorais", "listar_eleicoes", "listar_eleicoes_suplementares",
    "listar_estados_suplementares", "listar_cargos", "listar_municipios_eleitorais",
    "listar_candidatos", "buscar_candidato", "consultar_prestacao_contas",
    "resultado_nacional", "resultado_por_estado", "resultado_por_municipio",
    "mapa_resultado_estados", "apuracao_status", "resultado_eleicao",
):
    tse_server.remove_tool(tool_name)


@tse_server.tool(name="resultado_nacional")
async def tse_resultado_nacional(ano: int, cargo: str, ctx: Context, turno: int = 1) -> str:
    """Resultado nacional oficial do TSE; aceita cargos em linguagem natural, retorna ranking, apuração e fonte. 2022 presidencial usa arquivo histórico oficial."""
    cargo = _tse_normalize_cargo(cargo)
    await ctx.info(f"Consultando TSE: {cargo} {ano}, turno {turno}.")
    if ano == 2022 and cargo == "presidente":
        try:
            return await asyncio.to_thread(_tse_read_president_history_2022, turno)
        except (URLError, TimeoutError, ValueError, zipfile.BadZipFile):
            return await _tse_historic_results_notice(ano, "o resultado presidencial nacional")
    if ano == 2022:
        return "Em 2022, Governador, Senador e Deputados são resultados estaduais; informe uma UF. Prefeito/Vereador não fizeram parte das eleições gerais de 2022."
    if ano == 2024 and cargo in {"prefeito", "vereador"}:
        return f"A eleição de {cargo} em 2024 é municipal; consulte por UF e código TSE do município.{_tse_source_line('https://resultados.tse.jus.br/oficial/comum/config/ele-c.json')}"
    result, source = await _tse_resultado_regiao(ano, cargo, "br", turno)
    return _tse_result_text(f"Resultado nacional — {cargo.replace('_', ' ').title()} {ano} (turno {turno})", result, source)


@tse_server.tool(name="resultado_por_estado")
async def tse_resultado_por_estado(ano: int, cargo: str, uf: str, ctx: Context, turno: int = 1) -> str:
    """Resultado estadual oficial do TSE; aceita variantes naturais de cargo e retorna votos, percentual e fonte em lista curta."""
    cargo = _tse_normalize_cargo(cargo)
    uf = uf.strip().lower()
    await ctx.info(f"Consultando TSE: {cargo} {ano}, {uf.upper()}, turno {turno}.")
    if ano == 2022:
        return await _tse_historic_results_notice(ano, f"{cargo} em {uf.upper()}")
    if ano == 2024 and cargo in {"prefeito", "vereador"}:
        return f"Os resultados municipais de 2024 são publicados por município, não agregados por UF. Informe o código TSE do município.{_tse_source_line('https://resultados.tse.jus.br/oficial/comum/config/ele-c.json')}"
    result, source = await _tse_resultado_regiao(ano, cargo, uf, turno)
    return _tse_result_text(f"Resultado em {uf.upper()} — {cargo.replace('_', ' ').title()} {ano} (turno {turno})", result, source)


@tse_server.tool(name="resultado_por_municipio")
async def tse_resultado_por_municipio(ano: int, cargo: str, uf: str, cod_tse: str, ctx: Context, turno: int = 1) -> str:
    """Resultado municipal oficial do TSE; cargo aceita variantes naturais e cod_tse é o código eleitoral de cinco dígitos."""
    cargo = _tse_normalize_cargo(cargo)
    uf = uf.strip().lower()
    await ctx.info(f"Consultando TSE: {cargo} {ano}, município {cod_tse}/{uf.upper()}.")
    if ano == 2022:
        return await _tse_historic_results_notice(ano, f"{cargo} em {cod_tse}/{uf.upper()}")
    result, source = await _tse_resultado_municipio(ano, cargo, uf, cod_tse, turno)
    return _tse_result_text(f"Resultado em {uf.upper()} — {cargo.replace('_', ' ').title()} {ano} (turno {turno})", result, source, 30)


@tse_server.tool(name="mapa_resultado_estados")
async def tse_mapa_resultado_estados(ano: int, cargo: str, ctx: Context, turno: int = 1) -> str:
    """Vencedor mais votado por UF, com contagem de cobertura, lista de estados indisponíveis e fonte oficial."""
    cargo = _tse_normalize_cargo(cargo)
    await ctx.info(f"Consultando TSE: mapa {cargo} {ano}, turno {turno}.")
    if ano == 2022:
        return await _tse_historic_results_notice(ano, f"o mapa estadual de {cargo}")
    if ano == 2024 and cargo in {"prefeito", "vereador"}:
        return f"O TSE não publica totalização estadual de eleições municipais de 2024; consulte por município.{_tse_source_line('https://resultados.tse.jus.br/oficial/comum/config/ele-c.json')}"
    results = await asyncio.gather(*(_tse_resultado_regiao(ano, cargo, uf, turno) for uf in UFS_BRASIL))
    available = [(uf, result, source) for uf, (result, source) in zip(UFS_BRASIL, results) if result and result.candidatos]
    if not available:
        return f"A consulta não retornou arquivos estaduais para {cargo} {ano}, turno {turno}; isso não confirma ausência de resultados.{_tse_source_line(None)}"
    missing = sorted(set(UFS_BRASIL) - {uf for uf, _, _ in available})
    lines = [f"**Mapa eleitoral — {cargo.replace('_', ' ').title()} {ano} (turno {turno})**",
             f"UFs com resultado: {len(available)}/{len(UFS_BRASIL)}"]
    for uf, result, _ in sorted(available):
        winner = result.candidatos[0]
        votes = tse_tools.format_number_br(winner.votos, 0) if winner.votos is not None else "—"
        percent = f" ({winner.percentual}%)" if winner.percentual else ""
        lines.append(f"**{uf.upper()}** — {winner.nome or '—'}: {votes} votos{percent}")
    if missing:
        lines.append(f"Sem arquivo nesta consulta: {', '.join(state.upper() for state in missing)}. Isso não confirma ausência de resultados.")
    return "\n".join(lines) + _tse_source_line("https://resultados.tse.jus.br/oficial/comum/config/ele-c.json")


@tse_server.tool(name="apuracao_status")
async def tse_apuracao_status(ano: int, cargo: str, ctx: Context, uf: str = "br", turno: int = 1) -> str:
    """Status da apuração por região, com eleitorado e contagens oficiais do TSE."""
    cargo = _tse_normalize_cargo(cargo)
    region = uf.strip().lower()
    if ano == 2022 and cargo == "presidente" and region == "br":
        try:
            return await asyncio.to_thread(_tse_read_president_history_2022, turno)
        except (URLError, TimeoutError, ValueError, zipfile.BadZipFile):
            return await _tse_historic_results_notice(ano, "o status da totalização presidencial nacional")
    if ano == 2022:
        return await _tse_historic_results_notice(ano, f"o status de {cargo} em {region.upper()}")
    result, source = await _tse_resultado_regiao(ano, cargo, region, turno)
    if result is None:
        return f"Status de apuração indisponível para {cargo} {ano}, {region.upper()} (turno {turno}).{_tse_source_line(source)}"
    lines = [f"**Apuração — {cargo.replace('_', ' ').title()} {ano} (turno {turno})**", f"Abrangência: {region.upper()}"]
    for label, value in (("Seções", result.total_secoes), ("Apuradas", result.pct_apurado), ("Eleitorado", result.total_eleitores), ("Comparecimento", result.total_comparecimento), ("Abstenções", result.total_abstencoes)):
        if value is not None:
            formatted = tse_tools.format_number_br(value, 0) if label in {"Seções", "Eleitorado", "Comparecimento", "Abstenções"} else f"{value}%"
            lines.append(f"{label}: {formatted}")
    return "\n".join(lines) + _tse_source_line(source)


@tse_server.tool(name="resultado_eleicao")
async def tse_resultado_eleicao(ano: int, municipio: int, eleicao_id: int, cargo: int) -> str:
    """Resultado municipal via CDN oficial; municipio é o código TSE e eleicao_id o código oficial do pleito."""
    if ano == 2022:
        return await _tse_historic_results_notice(ano, f"o resultado municipal do código TSE {municipio}")
    cargo_name = next((name for name, code in CARGO_CODES_CDN.items() if int(code) == cargo), None)
    if cargo_name is None:
        return f"Cargo eleitoral {cargo} sem suporte no CDN do TSE. Consulte [cargos eleitorais](https://dadosabertos.tse.jus.br/)."
    uf = await _tse_municipality_uf(ano, municipio)
    if uf is None:
        return f"Não localizei o código TSE {municipio} na configuração de municípios de {ano}.{_tse_source_line(None)}"
    result, source = await _tse_resultado_municipio(ano, cargo_name, uf, str(municipio))
    if result is None:
        return f"Não encontrei resultado para o município/cargo informados; confirme a UF, ano e código TSE.{_tse_source_line(source)}"
    return _tse_result_text(f"Resultado municipal — {cargo_name.replace('_', ' ').title()} {ano} ({municipio}/{uf.upper()})", result, source, 30)


@tse_server.tool(name="anos_eleitorais")
async def tse_anos_eleitorais() -> str:
    """Anos ativos no CDN de resultados do TSE e arquivo histórico presidencial consultável."""
    config = await _tse_election_config()
    years = sorted({int(str(pleito.get("c", ""))[3:]) for pleito in config.get("pl", []) if str(pleito.get("c", "")).startswith("ele") and str(pleito.get("c", ""))[3:].isdigit()})
    if not years:
        return f"A configuração pública do TSE não retornou anos eleitorais.{_tse_source_line(None)}"
    lines = [f"CDN ativo do TSE: {', '.join(map(str, years))}."]
    lines.append("Arquivo histórico com totalização presidencial nacional: 2022 (1º e 2º turnos). Outros resultados de 2022 estão no dataset oficial, mas não são agregados automaticamente por esta ferramenta.")
    return "\n".join(lines) + _tse_source_line("https://resultados.tse.jus.br/oficial/comum/config/ele-c.json")


@tse_server.tool(name="listar_eleicoes")
async def tse_listar_eleicoes() -> str:
    """Lista pleitos no CDN ativo do TSE e indica o arquivo histórico de resultados 2022."""
    config = await _tse_election_config()
    rows = []
    for pleito in config.get("pl", []):
        year = str(pleito.get("c", ""))[3:]
        for election in pleito.get("e", []):
            name = str(election.get("nm") or "")
            if not name or "suplementar" in name.lower() or "consulta popular" in name.lower():
                continue
            rows.append((year, str(election.get("t") or 1), str(election.get("cd") or "—"), name))
    if not rows:
        return f"A configuração pública do TSE não retornou pleitos ordinários.{_tse_source_line(None)}"
    lines = ["**Eleições publicadas no CDN oficial do TSE**"]
    lines.extend(f"{year} · {turno}º turno · código {code} — {name}" for year, turno, code, name in rows[:30])
    lines.append("2022 · Eleições Gerais — arquivo histórico de totalização presidencial nacional (1º e 2º turnos); outros resultados estão no dataset oficial.")
    if len(rows) > 30:
        lines.append(f"Exibindo 30 de {len(rows)} pleitos.")
    return "\n".join(lines) + _tse_source_line("https://resultados.tse.jus.br/oficial/comum/config/ele-c.json")


@tse_server.tool(name="listar_eleicoes_suplementares")
async def tse_listar_eleicoes_suplementares(ano: int, uf: str) -> str:
    """Lista eleições suplementares publicadas pelo TSE para o ano e UF informados."""
    config = await _tse_election_config()
    rows = []
    for pleito in config.get("pl", []):
        if str(pleito.get("c", "")) != f"ele{ano}":
            continue
        for election in pleito.get("e", []):
            name = str(election.get("nm") or "")
            states = {str(area.get("cd", "")).upper() for area in election.get("abr", [])}
            if "suplementar" in name.lower() and uf.strip().upper() in states:
                rows.append(f"{election.get('cd')} · turno {election.get('t') or 1} · {name}")
    if not rows:
        return f"Nenhuma eleição suplementar de {ano} em {uf.upper()} consta na configuração ativa do TSE.{_tse_source_line('https://resultados.tse.jus.br/oficial/comum/config/ele-c.json')}"
    return "**Eleições suplementares**\n" + "\n".join(rows) + _tse_source_line("https://resultados.tse.jus.br/oficial/comum/config/ele-c.json")


@tse_server.tool(name="listar_estados_suplementares")
async def tse_listar_estados_suplementares(ano: int) -> str:
    """Lista UFs com eleição suplementar presente na configuração ativa do TSE."""
    config = await _tse_election_config()
    states = set()
    for pleito in config.get("pl", []):
        if str(pleito.get("c", "")) == f"ele{ano}":
            for election in pleito.get("e", []):
                if "suplementar" in str(election.get("nm") or "").lower():
                    states.update(str(area.get("cd", "")).upper() for area in election.get("abr", []) if area.get("cd"))
    if not states:
        return f"A configuração ativa do TSE não lista UFs com eleição suplementar em {ano}.{_tse_source_line('https://resultados.tse.jus.br/oficial/comum/config/ele-c.json')}"
    return f"UFs com eleição suplementar em {ano}: {', '.join(sorted(states))}.{_tse_source_line('https://resultados.tse.jus.br/oficial/comum/config/ele-c.json')}"


@tse_server.tool(name="listar_cargos")
async def tse_listar_cargos(eleicao_id: int, municipio: int) -> str:
    """Lista cargos publicados para o pleito. Aceita o ID DivulgaCand ou código CDN do TSE."""
    config = await _tse_election_config()
    codes = {}
    for pleito in config.get("pl", []):
        for election in pleito.get("e", []):
            if str(election.get("sqele", "")) != str(eleicao_id) and str(election.get("cd", "")) != str(eleicao_id):
                continue
            for area in election.get("abr", []):
                for position in area.get("cp", []):
                    if position.get("cd"):
                        codes[str(position["cd"]).zfill(4)] = str(position.get("ds") or "Cargo")
    if not codes:
        return f"Não localizei cargos para o pleito {eleicao_id} na configuração ativa do TSE.{_tse_source_line(None)}"
    lines = [f"**Cargos do pleito {eleicao_id}**"]
    lines.extend(f"{int(code)} · {name}" for code, name in sorted(codes.items()))
    return "\n".join(lines) + _tse_source_line("https://resultados.tse.jus.br/oficial/comum/config/ele-c.json")


@tse_server.tool(name="listar_municipios_eleitorais")
async def tse_listar_municipios_eleitorais(
    ano: int, uf: str, ctx: Context, turno: int = 1, municipio: str | None = None,
) -> str:
    """Lista códigos TSE/IBGE; use municipio para filtrar por nome ou código e manter a resposta curta."""
    try:
        records = await tse_client.listar_municipios_eleitorais(ano, uf, turno)
    except ValueError as exc:
        return str(exc)
    if municipio:
        query = municipio.strip().casefold()
        records = [m for m in records if query in (m.nome or "").casefold() or query in str(m.codigo_tse or "") or query in str(m.codigo_ibge or "")]
        limit = 20
    else:
        limit = 30
    if not records:
        return f"Nenhum município encontrado para {uf.upper()} {ano} com o filtro informado.{_tse_source_line(None)}"
    path = await _tse_resolve_result_path(ano, "prefeito", "br", turno)
    source = None
    if path:
        cycle, election_id, padded, _ = path
        source = f"{RESULTADOS_CDN_BASE}/{cycle}/{election_id}/config/mun-e{padded}-cm.json"
    lines = [f"**Municípios — {uf.upper()} {ano}** ({len(records)} correspondência(s))"]
    lines.extend(f"• {m.nome or '—'} · código TSE {m.codigo_tse or '—'} · IBGE {m.codigo_ibge or '—'}" for m in records[:limit])
    if len(records) > limit:
        lines.append(f"Exibindo {limit}; informe municipio para filtrar.")
    elif not municipio and len(records) > 0:
        lines.append("Para uma busca por nome, informe municipio.")
    return "\n".join(lines) + _tse_source_line(source)


def _tse_divulgacand_unavailable(ano: int, contas: bool = False) -> str:
    dataset = f"prestacao-de-contas-eleitorais-{ano}" if contas else f"candidatos-{ano}"
    label = "prestação de contas" if contas else "candidaturas"
    return (
        f"Consulta de {label} indisponível: a API DivulgaCand do TSE respondeu HTTP 403; "
        f"não há dados confirmados nesta chamada. Consulte o [dataset oficial do TSE]"
        f"(https://dadosabertos.tse.jus.br/dataset/{dataset})."
    )


def _tse_candidate_source(ano: int) -> str:
    return _tse_source_line(f"https://dadosabertos.tse.jus.br/dataset/candidatos-{ano}")


def _tse_candidate_field(row: dict[str, str], key: str) -> str:
    value = row.get(key, "").strip()
    return "—" if not value or value.startswith("#") else value


@tse_server.tool(name="listar_candidatos")
async def tse_listar_candidatos(ano: int, municipio: int, eleicao_id: int, cargo: int) -> str:
    """Lista candidaturas do arquivo oficial do TSE, com filtro por ano, município e cargo."""
    try:
        records, total = await _tse_candidate_query(ano, municipio, eleicao_id, cargo)
    except (URLError, TimeoutError, ValueError) as exc:
        return f"Não consegui ler o arquivo oficial de candidaturas: {exc}.{_tse_candidate_source(ano)}"
    if not records:
        return f"Nenhuma candidatura corresponde ao ano, município e cargo informados.{_tse_candidate_source(ano)}"
    lines = [f"**Candidatos — {records[0].get('DS_CARGO') or cargo} {ano}** ({total})"]
    for index, row in enumerate(sorted(records, key=lambda item: item.get("NM_URNA_CANDIDATO", ""))[:30], 1):
        status = _tse_candidate_field(row, "DS_SITUACAO_CANDIDATURA")
        status_text = f" · {status}" if status != "—" else ""
        lines.append(f"{index}. **{row.get('NM_URNA_CANDIDATO') or '—'}** · nº {row.get('NR_CANDIDATO') or '—'} · {row.get('SG_PARTIDO') or '—'}{status_text} · ID {row.get('SQ_CANDIDATO')}")
    if total > 30:
        lines.append(f"Exibindo 30 de {total} candidaturas.")
    return "\n".join(lines) + _tse_candidate_source(ano)


@tse_server.tool(name="buscar_candidato")
async def tse_buscar_candidato(ano: int, municipio: int, eleicao_id: int, candidato_id: int) -> str:
    """Consulta ficha pública do candidato por SQ_CANDIDATO no arquivo oficial do TSE."""
    try:
        records, _ = await _tse_candidate_query(ano, municipio, eleicao_id, 0, candidato_id)
    except (URLError, TimeoutError, ValueError) as exc:
        return f"Não consegui ler o arquivo oficial de candidaturas: {exc}.{_tse_candidate_source(ano)}"
    if not records:
        return f"O TSE não retornou candidatura com ID {candidato_id} no ano {ano}.{_tse_candidate_source(ano)}"
    row = records[0]
    lines = [
        f"**{row.get('NM_URNA_CANDIDATO') or 'Candidato'}**",
        f"Nome: {row.get('NM_CANDIDATO') or '—'}",
        f"Cargo: {row.get('DS_CARGO') or '—'} · número {row.get('NR_CANDIDATO') or '—'}",
        f"Partido: {row.get('SG_PARTIDO') or '—'}",
        f"Município/UF: {row.get('NM_UE') or '—'} / {row.get('SG_UF') or '—'}",
        f"Situação: {_tse_candidate_field(row, 'DS_SITUACAO_CANDIDATURA')} · totalização: {_tse_candidate_field(row, 'DS_SIT_TOT_TURNO')}",
        f"Escolaridade: {_tse_candidate_field(row, 'DS_GRAU_INSTRUCAO')} · ocupação: {_tse_candidate_field(row, 'DS_OCUPACAO')}",
        f"Gênero/raça: {_tse_candidate_field(row, 'DS_GENERO')} / {_tse_candidate_field(row, 'DS_COR_RACA')}",
        f"ID TSE: {row.get('SQ_CANDIDATO')}",
    ]
    return "\n".join(lines) + _tse_candidate_source(ano)


@tse_server.tool(name="consultar_prestacao_contas")
async def tse_consultar_prestacao_contas(
    eleicao_id: int, ano: int, municipio: int, cargo: int, candidato_id: int,
) -> str:
    """Consulta contas de campanha; informa bloqueio DivulgaCand e a fonte oficial alternativa."""
    try:
        return await tse_tools.consultar_prestacao_contas(eleicao_id, ano, municipio, cargo, candidato_id)
    except Exception as exc:
        if "HTTP 403" not in str(exc):
            raise
        return _tse_divulgacand_unavailable(ano, contas=True)

register_anvisa_tools(mcp)
register_inpe_tools(mcp)
patch_dados_gov_br(mcp)
register_pf_prf_tools(mcp)
register_defesa_civil_tools(mcp)
mcp.run(transport="streamable-http", host="0.0.0.0", port=8061)
