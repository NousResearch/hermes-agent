"""Pix: estatísticas abertas do Banco Central (OData Olinda).

Sem ano/mês, as ferramentas procuram o mês mais recente publicado voltando no
máximo `_RECUO_MESES` meses (antes eram 6 meses × 45 s, acima do timeout do
cliente). As consultas rodam em thread com o timeout comum de `_http.py`.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Annotated
from urllib.parse import quote, urlencode

from pydantic import Field

import _http
from _compat import ParametroInvalido
from _format import brl, celula, fonte, inteiro, mes_ano
from _geo import UF_IBGE

PIX_ODATA = "https://olinda.bcb.gov.br/olinda/servico/Pix_DadosAbertos/versao/v1/odata/"
_RECUO_MESES = 3
_REGIOES = {"N", "NE", "SE", "S", "CO"}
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
_MUNICIPIO_SELECT = (
    "AnoMes", "Municipio", "Estado", "Sigla_Regiao", "Regiao", "VL_PagadorPF", "QT_PagadorPF",
    "VL_PagadorPJ", "QT_PagadorPJ", "VL_RecebedorPF", "QT_RecebedorPF", "VL_RecebedorPJ",
    "QT_RecebedorPJ", "QT_PES_PagadorPF", "QT_PES_PagadorPJ", "QT_PES_RecebedorPF",
    "QT_PES_RecebedorPJ",
)
_FONTE = fonte(PIX_ODATA, "Banco Central do Brasil — Dados Abertos do Pix")

Ano = Annotated[int | None, Field(description="Ano (2020 em diante). Informe junto com mes.")]
Mes = Annotated[int | None, Field(description="Mês 1–12. Informe junto com ano; sem ambos, usa o mês mais recente publicado.")]


def month_filters(ano: int | None, mes: int | None) -> list[str]:
    if ano is not None and not 2020 <= ano <= datetime.now().year:
        raise ParametroInvalido("ano deve estar entre 2020 e o ano atual")
    if mes is not None and not 1 <= mes <= 12:
        raise ParametroInvalido("mes deve estar entre 1 e 12")
    if (ano is None) != (mes is None):
        raise ParametroInvalido("informe ano e mes juntos; a API do BCB consulta uma base mensal")
    return [f"AnoMes eq {ano}{mes:02d}"] if ano is not None else []


def odata_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def recent_months(count: int, today: datetime | None = None) -> list[str]:
    today = today or datetime.now()
    year, month = today.year, today.month
    periods = []
    for _ in range(count):
        periods.append(f"{year}{month:02d}")
        month -= 1
        if month == 0:
            year, month = year - 1, 12
    return periods


def _top(top: int, maximum: int) -> int:
    if top < 1:
        raise ParametroInvalido("top deve ser maior que zero")
    return min(top, maximum)


def _query_sync(endpoint: str, alias: str, database: str, filters: list[str], orderby: str, top: int, select) -> list[dict]:
    params = [(alias, odata_string(database)), ("$format", "json")]
    if filters:
        params.append(("$filter", " and ".join(filters)))
    params.extend((("$select", ",".join(select)), ("$orderby", orderby), ("$top", str(top))))
    url = PIX_ODATA + endpoint + "?" + urlencode(params, safe="$@", quote_via=quote)
    data = _http.get_json(url)
    return data.get("value", []) if isinstance(data, dict) else []


async def _query_latest(endpoint, alias, ano, mes, filters, orderby, top, select) -> list[dict]:
    periods = [f"{ano}{mes:02d}"] if ano is not None else recent_months(_RECUO_MESES)
    for period in periods:
        records = await asyncio.to_thread(_query_sync, endpoint, alias, period, filters, orderby, top, select)
        if records:
            return records
    return []


def _sem_registros(ano: int | None) -> str:
    janela = f"{_RECUO_MESES} meses mais recentes" if ano is None else "período informado"
    return f"O Banco Central não retornou registros para os filtros no {janela}.\n{_FONTE}"


def install(mcp) -> None:
    @mcp.tool
    async def pix_transacoes_por_municipio(
        municipio: Annotated[str | None, Field(description="Nome (parcial) ou código IBGE de 7 dígitos.")] = None,
        estado: Annotated[str | None, Field(description="UF (ex.: SP), código IBGE (35) ou nome do estado.")] = None,
        regiao: Annotated[str | None, Field(description="Sigla (N, NE, SE, S, CO) ou nome da região.")] = None,
        ano: Ano = None,
        mes: Mes = None,
        top: Annotated[int, Field(description="Máximo de municípios (1 a 50).")] = 10,
    ) -> str:
        """Totais mensais do Pix por município, estado ou região: valores e quantidades pagas e recebidas por PF e PJ.

        Dados agregados; não contém transações individuais nem identifica usuários.
        """
        limit = _top(top, 50)
        filters = month_filters(ano, mes)
        if municipio:
            filters.append(f"Municipio_Ibge eq {int(municipio)}" if municipio.isdigit()
                           else f"contains(Municipio,{odata_string(municipio.upper())})")
        if estado:
            state = estado.strip().upper()
            if state in UF_IBGE:
                filters.append(f"Estado_Ibge eq {UF_IBGE[state]}")
            elif state.isdigit():
                filters.append(f"Estado_Ibge eq {int(state)}")
            else:
                filters.append(f"Estado eq {odata_string(state)}")
        if regiao:
            region = regiao.strip().upper()
            filters.append(f"Sigla_Regiao eq {odata_string(region)}" if region in _REGIOES
                           else f"Regiao eq {odata_string(region)}")
        records = await _query_latest(
            "TransacoesPixPorMunicipio(DataBase=@DataBase)", "@DataBase", ano, mes, filters,
            "AnoMes desc,VL_PagadorPF desc", limit, _MUNICIPIO_SELECT,
        )
        if not records:
            return _sem_registros(ano)
        lines = [f"**Pix por município — {mes_ano(records[0].get('AnoMes'))}** (valores mensais)"]
        for row in records:
            lines.append(
                f"• **{celula(row.get('Municipio'))}/{celula(row.get('Estado'))}**\n"
                f"  Pago: PF {brl(row.get('VL_PagadorPF'))} ({inteiro(row.get('QT_PagadorPF'))} trans.) · "
                f"PJ {brl(row.get('VL_PagadorPJ'))} ({inteiro(row.get('QT_PagadorPJ'))})\n"
                f"  Recebido: PF {brl(row.get('VL_RecebedorPF'))} ({inteiro(row.get('QT_RecebedorPF'))}) · "
                f"PJ {brl(row.get('VL_RecebedorPJ'))} ({inteiro(row.get('QT_RecebedorPJ'))})\n"
                f"  Pessoas pagadoras PF/PJ: {inteiro(row.get('QT_PES_PagadorPF'))}/{inteiro(row.get('QT_PES_PagadorPJ'))} · "
                f"recebedoras PF/PJ: {inteiro(row.get('QT_PES_RecebedorPF'))}/{inteiro(row.get('QT_PES_RecebedorPJ'))}"
            )
        if len(records) == limit:
            lines.append(f"Exibindo os {limit} maiores por valor pago por PF; aumente top (até 50) ou filtre por estado/município.")
        lines.append(_FONTE)
        return "\n".join(lines)

    @mcp.tool
    async def pix_estatisticas_nacionais(
        ano: Ano = None,
        mes: Mes = None,
        pagador: Annotated[str | None, Field(description="PF ou PJ.")] = None,
        recebedor: Annotated[str | None, Field(description="PF ou PJ.")] = None,
        regiao_pagador: Annotated[str | None, Field(description="Região do pagador, como publicada pelo BCB.")] = None,
        regiao_recebedor: Annotated[str | None, Field(description="Região do recebedor, como publicada pelo BCB.")] = None,
        faixa_etaria_pagador: Annotated[str | None, Field(description="Faixa etária do pagador, como publicada pelo BCB.")] = None,
        faixa_etaria_recebedor: Annotated[str | None, Field(description="Faixa etária do recebedor, como publicada pelo BCB.")] = None,
        forma_iniciacao: Annotated[str | None, Field(description="Forma de iniciação (ex.: chave, QR code), como publicada pelo BCB.")] = None,
        finalidade: Annotated[str | None, Field(description="Finalidade, como publicada pelo BCB.")] = None,
        natureza: Annotated[str | None, Field(description="Natureza (ex.: P2P, P2B), como publicada pelo BCB.")] = None,
        top: Annotated[int, Field(description="Máximo de combinações (1 a 50).")] = 10,
    ) -> str:
        """Estatísticas nacionais agregadas do Pix por perfil (PF/PJ), região, idade, forma de iniciação, natureza e finalidade."""
        limit = _top(top, 50)
        filters = month_filters(ano, mes)
        values = {
            "pagador": pagador, "recebedor": recebedor, "regiao_pagador": regiao_pagador,
            "regiao_recebedor": regiao_recebedor, "faixa_etaria_pagador": faixa_etaria_pagador,
            "faixa_etaria_recebedor": faixa_etaria_recebedor, "forma_iniciacao": forma_iniciacao,
            "finalidade": finalidade, "natureza": natureza,
        }
        dimensions = (
            ("pagador", "PAG_PFPJ", True), ("recebedor", "REC_PFPJ", True),
            ("regiao_pagador", "PAG_REGIAO", False), ("regiao_recebedor", "REC_REGIAO", False),
            ("faixa_etaria_pagador", "PAG_IDADE", False), ("faixa_etaria_recebedor", "REC_IDADE", False),
            ("forma_iniciacao", "FORMAINICIACAO", False), ("finalidade", "FINALIDADE", False),
            ("natureza", "NATUREZA", False),
        )
        for argument, field, pf_pj in dimensions:
            value = values[argument]
            if value:
                normalized = value.strip().upper() if pf_pj else value.strip()
                if pf_pj and normalized not in {"PF", "PJ"}:
                    raise ParametroInvalido(f"{argument} aceita somente PF ou PJ")
                filters.append(f"{field} eq {odata_string(normalized)}")
        records = await _query_latest(
            "EstatisticasTransacoesPix(Database=@Database)", "@Database", ano, mes, filters,
            "AnoMes desc,VALOR desc", limit, _PIX_SELECT,
        )
        if not records:
            return _sem_registros(ano)
        lines = [f"**Pix — estatísticas nacionais, {mes_ano(records[0].get('AnoMes'))}**"]
        for row in records:
            perfil = f"{celula(row.get('PAG_PFPJ'))}→{celula(row.get('REC_PFPJ'))}"
            detalhes = " · ".join(
                f"{rotulo} {celula(row.get(campo))}" for rotulo, campo in (
                    ("natureza", "NATUREZA"), ("finalidade", "FINALIDADE"), ("iniciação", "FORMAINICIACAO"),
                    ("região pag.", "PAG_REGIAO"), ("idade pag.", "PAG_IDADE"),
                ) if row.get(campo)
            )
            lines.append(f"• **{perfil}** — {brl(row.get('VALOR'))} em {inteiro(row.get('QUANTIDADE'))} transações"
                         + (f"\n  {detalhes}" if detalhes else ""))
        if len(records) == limit:
            lines.append(f"Exibindo as {limit} maiores combinações por valor; filtre por perfil ou aumente top (até 50).")
        lines.append(_FONTE)
        return "\n".join(lines)

    @mcp.tool
    async def pix_contestacoes_fraudes_med(
        ano: Ano = None,
        mes: Mes = None,
        top: Annotated[int, Field(description="Meses a listar (1 a 60), do mais recente para o mais antigo.")] = 12,
    ) -> str:
        """Contestações de Pix e devoluções pelo MED (Mecanismo Especial de Devolução), por mês.

        Trata de suspeitas registradas no MED, não de uma lista de fraudes confirmadas.
        """
        limit = _top(top, 60)
        filters = month_filters(ano, mes)
        records = await _query_latest(
            "EstatisticasFraudesPix(Database=@Database)", "@Database", ano, mes, filters,
            "AnoMes desc", 1 if ano is not None else limit, _MED_SELECT,
        )
        if not records:
            return _sem_registros(ano)
        lines = ["**Pix — contestações e devoluções pelo MED**"]
        for row in records[:limit]:
            lines.append(
                f"• **{mes_ano(row.get('AnoMes'))}** — {inteiro(row.get('QtdePixcontestados'))} contestados "
                f"({inteiro(row.get('Qtdecontestacoesaceitas'))} aceitos, {inteiro(row.get('Qtdecontestacoesrejeitadas'))} rejeitados); "
                f"valor aceito {brl(row.get('ValorPixcontestadosaceitos'))}\n"
                f"  Devolvido: integral {inteiro(row.get('QuantidadedevolvidaintegralmentepormeiodoMED'))} "
                f"({brl(row.get('ValorPixdevolvidosintegralmente'))}) · parcial "
                f"{inteiro(row.get('QuantidadedevolvidaparcialmentepormeiodoMED'))} ({brl(row.get('ValorPixdevolvidosparcialmente'))}) · "
                f"residual não devolvido {brl(row.get('ValorPixresidualnaodevolvido'))} · percentual de devolução {celula(row.get('PercentualdeDevolucao'))}"
            )
        lines.append(_FONTE)
        return "\n".join(lines)
