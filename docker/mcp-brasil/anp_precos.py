"""ANP: preços de combustíveis (série histórica) com respostas compactas, período efetivo e fonte."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta
from typing import Any

import httpx
from fastmcp import Context

from _compat import feature_server, replace_tools
from mcp_brasil._shared.datasets import executar_query, get_status, refresh_dataset
from mcp_brasil._shared.formatting import format_brl, format_number_br
from mcp_brasil.datasets import anp_precos as dataset
from mcp_brasil.datasets.anp_precos import prompts, resources, tools


SERIE_URL = (
    "https://www.gov.br/anp/pt-br/centrais-de-conteudo/dados-abertos/"
    "serie-historica-de-precos-de-combustiveis"
)
DSAN_BASE = (
    "https://www.gov.br/anp/pt-br/centrais-de-conteudo/dados-abertos/"
    "arquivos/shpc/dsan"
)
RECENT_BASE = (
    "https://www.gov.br/anp/pt-br/centrais-de-conteudo/dados-abertos/"
    "arquivos/shpc/qus"
)
FUEL_KEYS = ("gasolina_etanol", "diesel_gnv", "glp")
FUEL_NAMES = {
    "gasolina_etanol": "gasolina-etanol",
    "diesel_gnv": "diesel-gnv",
    "glp": "glp",
}

# The ANP keeps historical monthly files by year. In 2026 it changed several
# filenames; these names are copied from the official monthly archive index.
FILES_2026 = {
    1: {
        "gasolina_etanol": "01-dados-abertos-precos-gasolina-etanol.csv",
        "diesel_gnv": "01-dados-abertos-precos-diesel-gnv.csv",
        "glp": "01-dados-abertos-precos-glp.csv",
    },
    2: {
        "gasolina_etanol": "02-cados-abertos-preco-gasolina-etanol.csv",
        "diesel_gnv": "02-dados-abertos-precos-diesel-gnv.csv",
        "glp": "02-dados-abertos-precos-glp.csv",
    },
    3: {
        "gasolina_etanol": "03-dados-abertos-precos-gasolina-etanol.csv",
        "diesel_gnv": "03-dados-abertos-precos-diesel-gnv.csv",
        "glp": "03-dados-abertos-precos-glp.csv",
    },
    4: {
        "gasolina_etanol": "04-dados-abertos-precos-gasolina-etanol",
        "diesel_gnv": "04-dados-abertos-precos-diesel-gnv",
        "glp": "04-dados-abertos-precos-glp",
    },
    5: {
        "gasolina_etanol": "05-dados-abertos-precos-gasolina-etanol.csv",
        "diesel_gnv": "05-dados-abertos-precos-diesel-gnv.csv",
        "glp": "05-dados-abertos-precos-glp.csv",
    },
    6: {
        key: f"06-dados-abertos-precos-2026-06-{name}.csv"
        for key, name in FUEL_NAMES.items()
    },
    7: {
        key: f"07-dados-abertos-precos-{name}.csv"
        for key, name in FUEL_NAMES.items()
    },
    8: {
        key: f"08-dados-abertos-precos-2026-08-{name}.csv"
        for key, name in FUEL_NAMES.items()
    },
    9: {
        key: f"09-dados-abertos-precos-2026-09-{name}.csv"
        for key, name in FUEL_NAMES.items()
    },
    10: {key: f"10-{name}.csv" for key, name in FUEL_NAMES.items()},
}


def _build_sources(original_sources: tuple[tuple[str, str | None, str], ...]):
    sources = list(original_sources)
    for month in range(1, 13):
        for key, name in FUEL_NAMES.items():
            filename = f"precos-{name}-{month:02d}.csv"
            sources.append(
                (f"{DSAN_BASE}/2025/{filename}", None, f"anp_2025_{month:02d}_{key}")
            )
    for month, files in FILES_2026.items():
        for key, filename in files.items():
            sources.append(
                (f"{DSAN_BASE}/2026/{filename}", None, f"anp_2026_{month:02d}_{key}")
            )
    for key, name in FUEL_NAMES.items():
        filename = f"ultimas-4-semanas-{name}.csv"
        sources.append(
            (f"{RECENT_BASE}/{filename}", None, f"anp_ultimas_4_semanas_{key}")
        )
    return tuple(sources)


def _as_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


def _date_br(value: Any) -> str:
    parsed = _as_date(value)
    return parsed.strftime("%d/%m/%Y") if parsed else "—"


def _source_line() -> str:
    return f"Fonte: [ANP — Série histórica]({SERIE_URL})"


def _unit_label(value: Any) -> str:
    if not value:
        return ""
    normalized = str(value).lower()
    if "13kg" in normalized or "13 kg" in normalized:
        return "/ botijão de 13 kg"
    if "litro" in normalized:
        return "/ litro"
    if "m³" in normalized or "m3" in normalized:
        return "/ m³"
    return f"/ {value}"


async def _date_range(where: list[str], params: list[Any]):
    sql = (
        "SELECT MIN(CAST(data_coleta AS DATE)) AS inicio, "
        "MAX(CAST(data_coleta AS DATE)) AS fim "
        f'FROM "{dataset.DATASET_TABLE}" WHERE {" AND ".join(where)}'
    )
    rows = await executar_query(dataset.DATASET_SPEC, sql, params)
    return (rows[0] if rows else {})


async def _period_scope(
    uf: str,
    produto: str,
    ano: int | None,
    mes: int | None,
):
    where = [
        "UPPER(TRIM(estado)) = ?",
        "strip_accents(produto) ILIKE strip_accents(?)",
        "valor_venda IS NOT NULL",
    ]
    params: list[Any] = [uf.strip().upper(), f"%{produto.strip()}%"]
    if mes is not None and ano is None:
        return None
    if ano is None:
        all_dates = await _date_range(where, params)
        latest = _as_date(all_dates.get("fim"))
        if latest is None:
            return (where, params, None, None, "sem coletas")
        start = latest - timedelta(days=27)
        where.append("CAST(data_coleta AS DATE) BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)")
        params.extend([start.isoformat(), latest.isoformat()])
        label = (
            "últimas 4 semanas"
            if latest >= date.today() - timedelta(days=35)
            else "últimas coletas disponíveis; base desatualizada"
        )
        return (where, params, start, latest, label)
    where.append("EXTRACT(YEAR FROM CAST(data_coleta AS DATE)) = ?")
    params.append(ano)
    if mes is not None:
        if not 1 <= mes <= 12:
            return None
        where.append("EXTRACT(MONTH FROM CAST(data_coleta AS DATE)) = ?")
        params.append(mes)
    dates = await _date_range(where, params)
    start = _as_date(dates.get("inicio"))
    end = _as_date(dates.get("fim"))
    label = f"{mes:02d}/{ano}" if mes else str(ano)
    return (where, params, start, end, label)


def _period_text(start: date | None, end: date | None) -> str:
    if start is None or end is None:
        return "sem coletas no período"
    return f"{start:%d/%m/%Y}–{end:%d/%m/%Y}"


async def _info_anp_precos(ctx: Context) -> str:
    await ctx.info("Consultando cache e cobertura de preços da ANP...")
    status = await get_status(dataset.DATASET_SPEC)
    if not status["cached"]:
        return (
            "**ANP — preços de combustíveis**\n"
            "A base ainda não foi carregada. A primeira consulta fará o download.\n\n"
            + _source_line()
        )
    dates = await _date_range(["data_coleta IS NOT NULL"], [])
    lines = [
        "**ANP — preços de combustíveis**",
        f"- Registros: {format_number_br(status['row_count'], 0)}",
        f"- Coletas disponíveis: {_period_text(_as_date(dates.get('inicio')), _as_date(dates.get('fim')))}",
        f"- Cache local: atualizado há {status['age_days']:.1f} dias (TTL {status['ttl_days']} dias)",
        "- A data do cache indica quando os arquivos foram baixados; a cobertura é mostrada separadamente.",
        _source_line(),
    ]
    return "\n".join(lines)


async def _refresh_anp_precos(ctx: Context) -> str:
    await ctx.info("Atualizando os dados ANP de 2024, 2025, 2026 e quatro semanas recentes...")
    try:
        result = await refresh_dataset(dataset.DATASET_SPEC)
    except httpx.HTTPError:
        status = await get_status(dataset.DATASET_SPEC)
        return (
            "A origem da ANP interrompeu o download; o cache anterior foi mantido. "
            f"Cobertura atual: {format_number_br(status.get('row_count', 0), 0)} registros. "
            "Tente atualizar novamente mais tarde ou consulte o período disponível.\n\n"
            + _source_line()
        )
    status = await get_status(dataset.DATASET_SPEC)
    dates = await _date_range(["data_coleta IS NOT NULL"], [])
    return (
        "**Base ANP atualizada**\n"
        f"- Registros: {format_number_br(result.row_count, 0)}\n"
        f"- Coletas: {_period_text(_as_date(dates.get('inicio')), _as_date(dates.get('fim')))}\n"
        f"- Tamanho local: {status['size_bytes'] / 1024 / 1024:.1f} MB\n"
        + _source_line()
    )


async def _precos_por_municipio(
    municipio: str,
    uf: str,
    produto: str | None = None,
    ano: int | None = None,
    mes: int | None = None,
    limite: int = 10,
) -> str:
    limite = max(1, min(limite, 25))
    if mes is not None and ano is None:
        return "Para filtrar por mês, informe também o ano."
    where = [
        "UPPER(TRIM(estado)) = ?",
        "strip_accents(municipio) ILIKE strip_accents(?)",
        "valor_venda IS NOT NULL",
    ]
    params: list[Any] = [uf.strip().upper(), f"%{municipio.strip()}%"]
    if produto:
        where.append("strip_accents(produto) ILIKE strip_accents(?)")
        params.append(f"%{produto.strip()}%")
    if ano is not None:
        where.append("EXTRACT(YEAR FROM CAST(data_coleta AS DATE)) = ?")
        params.append(ano)
    if mes is not None:
        if not 1 <= mes <= 12:
            return "O mês deve estar entre 1 e 12."
        where.append("EXTRACT(MONTH FROM CAST(data_coleta AS DATE)) = ?")
        params.append(mes)
    date_where = [*where]
    date_params = list(params)
    dates = await _date_range(date_where, date_params)
    rows = await executar_query(
        dataset.DATASET_SPEC,
        "SELECT data_coleta, municipio, produto, bandeira, revenda, valor_venda, unidade "
        f'FROM "{dataset.DATASET_TABLE}" WHERE {" AND ".join(where)} '
        f"ORDER BY CAST(data_coleta AS DATE) DESC LIMIT {limite}",
        params,
    )
    coverage = _period_text(_as_date(dates.get("inicio")), _as_date(dates.get("fim")))
    if not rows:
        target = f"{municipio}/{uf.upper()}"
        item = f" de {produto}" if produto else ""
        if dates.get("inicio") is None:
            all_dates = await _date_range(["data_coleta IS NOT NULL"], [])
            coverage = _period_text(
                _as_date(all_dates.get("inicio")), _as_date(all_dates.get("fim"))
            )
        return (
            f"Sem amostras ANP para {target}{item}. Base disponível: {coverage}. "
            "Tente outro período ou consulte a média estadual.\n\n"
            + _source_line()
        )
    entries = []
    for row in rows:
        price = format_brl(float(row["valor_venda"])) if row.get("valor_venda") is not None else "—"
        unit = _unit_label(row.get("unidade"))
        entries.append(
            f"• **{row.get('produto') or 'Combustível'} — {price}{unit}**\n"
            f"  {_date_br(row.get('data_coleta'))} · {(row.get('revenda') or 'Posto sem nome')[:42]} · "
            f"{(row.get('bandeira') or 'bandeira não informada')[:22]}"
        )
    title = f"**Preços ANP — {municipio}/{uf.upper()}**"
    if produto:
        title += f" · {produto}"
    return f"{title}\n{coverage}\n\n" + "\n".join(entries) + "\n\n" + _source_line()


async def _media_preco_uf(
    uf: str,
    produto: str,
    ano: int | None = None,
    mes: int | None = None,
) -> str:
    scope = await _period_scope(uf, produto, ano, mes)
    if scope is None:
        return "Para filtrar por mês, informe também o ano."
    where, params, start, end, label = scope
    sql = (
        "SELECT COUNT(*) AS amostras, AVG(valor_venda) AS media, "
        "MIN(valor_venda) AS minimo, MAX(valor_venda) AS maximo, "
        "MAX(unidade) AS unidade "
        f'FROM "{dataset.DATASET_TABLE}" WHERE {" AND ".join(where)}'
    )
    rows = await executar_query(dataset.DATASET_SPEC, sql, params)
    if not rows or not rows[0].get("amostras"):
        return f"Sem coletas ANP para {produto}/{uf.upper()} em {label}.\n\n{_source_line()}"
    row = rows[0]
    unit = _unit_label(row.get("unidade"))
    return (
        f"**{produto} — {uf.upper()}**\n"
        f"Período: {_period_text(start, end)} ({label})\n"
        f"Média: **{format_brl(float(row['media']))}{unit}** · "
        f"Mín. {format_brl(float(row['minimo']))} · Máx. {format_brl(float(row['maximo']))}\n"
        f"Amostras: {format_number_br(int(row['amostras']), 0)}\n\n"
        + _source_line()
    )


async def _media_preco_por_bandeira(
    uf: str,
    produto: str,
    ano: int | None = None,
    mes: int | None = None,
    limite: int = 8,
) -> str:
    scope = await _period_scope(uf, produto, ano, mes)
    if scope is None:
        return "Para filtrar por mês, informe também o ano."
    where, params, start, end, label = scope
    limit = max(1, min(limite, 15))
    rows = await executar_query(
        dataset.DATASET_SPEC,
        "SELECT bandeira, COUNT(*) AS amostras, AVG(valor_venda) AS media, "
        "MAX(unidade) AS unidade "
        f'FROM "{dataset.DATASET_TABLE}" WHERE {" AND ".join(where)} '
        f"GROUP BY bandeira ORDER BY amostras DESC LIMIT {limit}",
        params,
    )
    if not rows:
        return f"Sem coletas ANP para {produto}/{uf.upper()} em {label}.\n\n{_source_line()}"
    unit = _unit_label(rows[0].get("unidade"))
    lines = [
        f"**Preço por bandeira — {produto}/{uf.upper()}**",
        f"Período: {_period_text(start, end)} ({label})",
    ]
    lines.extend(
        f"• {row.get('bandeira') or 'Não informada'}: **{format_brl(float(row['media']))}{unit}** "
        f"({format_number_br(int(row['amostras']), 0)} amostras)"
        for row in rows
    )
    return "\n".join(lines) + "\n\n" + _source_line()


async def _top_postos_caros(
    uf: str,
    produto: str,
    ano: int | None = None,
    mes: int | None = None,
    limite: int = 8,
) -> str:
    scope = await _period_scope(uf, produto, ano, mes)
    if scope is None:
        return "Para filtrar por mês, informe também o ano."
    where, params, start, end, label = scope
    limit = max(1, min(limite, 15))
    rows = await executar_query(
        dataset.DATASET_SPEC,
        "SELECT revenda, municipio, bandeira, MAX(valor_venda) AS preco_max, "
        "MAX(unidade) AS unidade "
        f'FROM "{dataset.DATASET_TABLE}" WHERE {" AND ".join(where)} '
        "GROUP BY revenda, municipio, bandeira "
        f"ORDER BY preco_max DESC LIMIT {limit}",
        params,
    )
    if not rows:
        return f"Sem coletas ANP para {produto}/{uf.upper()} em {label}.\n\n{_source_line()}"
    unit = _unit_label(rows[0].get("unidade"))
    lines = [
        f"**Postos com maior preço observado — {produto}/{uf.upper()}**",
        f"Período: {_period_text(start, end)} ({label})",
    ]
    lines.extend(
        f"• **{format_brl(float(row['preco_max']))}{unit}** · "
        f"{row.get('revenda') or 'Revenda sem nome'} · {row.get('municipio') or '—'} · "
        f"{row.get('bandeira') or 'bandeira não informada'}"
        for row in rows
    )
    return "\n".join(lines) + "\n\n" + _source_line()


def install(mcp) -> None:
    spec = replace(
        dataset.DATASET_SPEC,
        url=dataset.DATASET_SPEC.sources[0][0],
        sources=_build_sources(dataset.DATASET_SPEC.sources),
        ttl_days=7,
        approx_size_mb=360,
        description=(
            "Preços semanais ANP por posto e município, com histórico 2024–2026 "
            "e arquivos das quatro semanas mais recentes."
        ),
    )
    dataset.DATASET_SPEC = spec
    for module in (tools, resources, prompts):
        module.DATASET_SPEC = spec
    dataset.FEATURE_META = replace(
        dataset.FEATURE_META,
        description=(
            "Preços semanais de combustíveis pesquisados pela ANP, com histórico "
            "2024–2026 e atualização semanal em cache local."
        ),
    )

    server = feature_server("anp_precos")
    if server is None:
        return
    replace_tools(server, "anp_precos", (
        "info_anp_precos", "precos_por_municipio", "media_preco_uf",
        "media_preco_por_bandeira", "top_postos_caros", "refrescar_anp_precos",
    ))

    @server.tool(name="info_anp_precos")
    async def info_anp_precos(ctx: Context) -> str:
        """Mostra cache, período efetivo das coletas e fonte oficial da ANP."""
        return await _info_anp_precos(ctx)

    @server.tool(name="precos_por_municipio")
    async def precos_por_municipio(
        municipio: str,
        uf: str,
        produto: str | None = None,
        ano: int | None = None,
        mes: int | None = None,
        limite: int = 10,
    ) -> str:
        """Lista preços por município, produto e período; datas em DD/MM/AAAA."""
        return await _precos_por_municipio(municipio, uf, produto, ano, mes, limite)

    @server.tool(name="media_preco_uf")
    async def media_preco_uf(
        uf: str,
        produto: str,
        ano: int | None = None,
        mes: int | None = None,
    ) -> str:
        """Resume preço médio, mínimo e máximo na janela recente ou período histórico."""
        return await _media_preco_uf(uf, produto, ano, mes)

    @server.tool(name="media_preco_por_bandeira")
    async def media_preco_por_bandeira(
        uf: str,
        produto: str,
        ano: int | None = None,
        mes: int | None = None,
        limite: int = 8,
    ) -> str:
        """Compara médias por bandeira; sem ano/mês usa as quatro semanas mais recentes."""
        return await _media_preco_por_bandeira(uf, produto, ano, mes, limite)

    @server.tool(name="top_postos_caros")
    async def top_postos_caros(
        uf: str,
        produto: str,
        ano: int | None = None,
        mes: int | None = None,
        limite: int = 8,
    ) -> str:
        """Lista os maiores preços observados, com período explícito e limite compacto."""
        return await _top_postos_caros(uf, produto, ano, mes, limite)

    @server.tool(name="refrescar_anp_precos")
    async def refrescar_anp_precos(ctx: Context) -> str:
        """Atualiza o histórico ANP e os arquivos das quatro semanas recentes."""
        return await _refresh_anp_precos(ctx)
