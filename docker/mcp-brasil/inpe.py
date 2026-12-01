"""Local adapters for the current public INPE and TerraBrasilis data services."""

from __future__ import annotations

import asyncio
import csv
import json
import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import date, timedelta
from html.parser import HTMLParser

from fastmcp import Context


FOCUS_DIR = "https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/diario/Brasil/"
FOCUS_INDEX = "https://terrabrasilis.dpi.inpe.br/queimadas/portal/pages/secao_downloads/dados-abertos/"
TERRABRASILIS = "https://terrabrasilis.dpi.inpe.br/geoserver/ows"
TERRABRASILIS_PAGE = "https://terrabrasilis.dpi.inpe.br/acesso-aos-dados/"
DETER_PAGE = "https://terrabrasilis.dpi.inpe.br/app/map/alerts?hl=pt-br"
PRODES_PAGE = "https://terrabrasilis.dpi.inpe.br/app/map/deforestation?hl=pt-br"
PAGE_COUNT = 20
MAX_FOCUS_DAYS = 7
MAX_WFS_FEATURES = 100_000

UF_CODES = {
    "AC": "12", "AL": "27", "AP": "16", "AM": "13", "BA": "29", "CE": "23",
    "DF": "53", "ES": "32", "GO": "52", "MA": "21", "MT": "51", "MS": "50",
    "MG": "31", "PA": "15", "PB": "25", "PR": "41", "PE": "26", "PI": "22",
    "RJ": "33", "RN": "24", "RS": "43", "RO": "11", "RR": "14", "SC": "42",
    "SP": "35", "SE": "28", "TO": "17",
}
UF_NAMES = {
    "AC": "ACRE", "AL": "ALAGOAS", "AP": "AMAPÁ", "AM": "AMAZONAS", "BA": "BAHIA",
    "CE": "CEARÁ", "DF": "DISTRITO FEDERAL", "ES": "ESPÍRITO SANTO", "GO": "GOIÁS",
    "MA": "MARANHÃO", "MT": "MATO GROSSO", "MS": "MATO GROSSO DO SUL", "MG": "MINAS GERAIS",
    "PA": "PARÁ", "PB": "PARAÍBA", "PR": "PARANÁ", "PE": "PERNAMBUCO", "PI": "PIAUÍ",
    "RJ": "RIO DE JANEIRO", "RN": "RIO GRANDE DO NORTE", "RS": "RIO GRANDE DO SUL",
    "RO": "RONDÔNIA", "RR": "RORAIMA", "SC": "SANTA CATARINA", "SP": "SÃO PAULO",
    "SE": "SERGIPE", "TO": "TOCANTINS",
}
PRODES_LAYERS = {
    "amazonia": ("prodes-amazon-nb:yearly_deforestation_biome", "Amazônia"),
    "cerrado": ("prodes-cerrado-nb:yearly_deforestation", "Cerrado"),
    "caatinga": ("prodes-caatinga-nb:yearly_deforestation", "Caatinga"),
    "mata_atlantica": ("prodes-mata-atlantica-nb:yearly_deforestation", "Mata Atlântica"),
    "pampa": ("prodes-pampa-nb:yearly_deforestation", "Pampa"),
    "pantanal": ("prodes-pantanal-nb:yearly_deforestation", "Pantanal"),
}
DETER_LAYERS = {
    "amazonia": ("deter-amz:deter_amz", "Amazônia"),
    "cerrado": ("deter-cerrado-nb:deter_cerrado", "Cerrado"),
}


class _DirectoryLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "a":
            href = dict(attrs).get("href", "")
            match = re.fullmatch(r"focos_diario_br_(\d{8})\.csv", href)
            if match:
                self.names.append(match.group(1))


def _request_bytes(url: str, timeout: int = 50) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "MCP-Brasil-INPE/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


async def _fetch_bytes(url: str, timeout: int = 50) -> bytes:
    return await asyncio.to_thread(_request_bytes, url, timeout)


async def _available_focus_dates() -> list[str]:
    page = (await _fetch_bytes(FOCUS_DIR)).decode("utf-8", "replace")
    links = _DirectoryLinks()
    links.feed(page)
    return sorted(set(links.names))


def _normalize(value: str) -> str:
    folded = unicodedata.normalize("NFKD", value.casefold())
    return "".join(ch for ch in folded if not unicodedata.combining(ch))


def _format_number(value: object, decimals: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _parse_date(value: str | None, name: str) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{name} deve usar o formato YYYY-MM-DD.") from exc


def _focus_date_range(data_inicio: str | None, data_fim: str | None, latest: date) -> tuple[date, date]:
    start = _parse_date(data_inicio, "data_inicio")
    end = _parse_date(data_fim, "data_fim")
    if start is None and end is None:
        return latest, latest
    start = start or end
    end = end or start
    if start > end:
        raise ValueError("data_inicio não pode ser posterior a data_fim.")
    if (end - start).days >= MAX_FOCUS_DAYS:
        raise ValueError("O intervalo máximo por consulta é de 7 dias.")
    return start, end


async def _read_focus_file(day: date) -> tuple[str, list[dict[str, str]]]:
    name = f"focos_diario_br_{day:%Y%m%d}.csv"
    url = FOCUS_DIR + name
    data = await _fetch_bytes(url)
    text = data.decode("utf-8-sig", "replace")
    return url, list(csv.DictReader(text.splitlines()))


def _matches_uf(row: dict[str, str], state: str | None) -> bool:
    if not state:
        return True
    state = state.upper()
    return row.get("estado_id", "").strip() == UF_CODES[state] or _normalize(row.get("estado", "")) == _normalize(UF_NAMES[state])


async def _focus_rows(estado: str | None, data_inicio: str | None, data_fim: str | None, satelite: str | None) -> tuple[list[dict[str, str]], list[str], str]:
    dates = await _available_focus_dates()
    if not dates:
        raise RuntimeError("O índice oficial do INPE não publicou arquivos diários disponíveis.")
    latest = date.fromisoformat(f"{dates[-1][:4]}-{dates[-1][4:6]}-{dates[-1][6:]}")
    start, end = _focus_date_range(data_inicio, data_fim, latest)
    listed = set(dates)
    selected = [start + timedelta(days=offset) for offset in range((end - start).days + 1)]
    missing = [day.isoformat() for day in selected if day.strftime("%Y%m%d") not in listed]
    if missing:
        raise RuntimeError(f"O INPE ainda não publicou CSV diário para: {', '.join(missing)}.")
    records: list[dict[str, str]] = []
    sources: list[str] = []
    for day in selected:
        url, rows = await _read_focus_file(day)
        sources.append(url)
        for row in rows:
            if _matches_uf(row, estado) and (not satelite or _normalize(row.get("satelite", "")) == _normalize(satelite)):
                records.append(row)
    records.sort(key=lambda row: row.get("data_hora_gmt", ""), reverse=True)
    return records, sources, f"{start.isoformat()} a {end.isoformat()}"


def _wfs_url(params: dict[str, str | int]) -> str:
    return TERRABRASILIS + "?" + urllib.parse.urlencode(params)


async def _wfs_json(params: dict[str, str | int]) -> dict:
    raw = await _fetch_bytes(_wfs_url(params), timeout=90)
    payload = json.loads(raw)
    if "features" not in payload:
        raise RuntimeError("O GeoServer do TerraBrasilis retornou uma resposta inesperada.")
    return payload


def _cql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _state_filter(state: str, field: str) -> str:
    code = state.upper()
    return f"({field}={_cql_literal(code)} OR {field}={_cql_literal(UF_NAMES[code])})"


def _source_line(url: str) -> str:
    return f"Fonte: [INPE / TerraBrasilis]({url})"


def register_inpe_tools(mcp) -> None:
    """Replace the legacy 404 endpoints and keep the original tool contracts."""
    provider = next(
        item for item in mcp.providers
        if any(getattr(transform, "_prefix", None) == "inpe" for transform in item._transforms)
    )
    server = provider._inner.server
    for name in ("buscar_focos_queimadas", "consultar_desmatamento", "alertas_deter", "dados_satelite"):
        server.remove_tool(name)

    @server.tool(name="buscar_focos_queimadas")
    async def buscar_focos_queimadas(
        ctx: Context,
        estado: str | None = None,
        data_inicio: str | None = None,
        data_fim: str | None = None,
        satelite: str | None = None,
        limite: int = 50,
    ) -> str:
        """Busca focos de fogo nos CSVs diários oficiais do Programa Queimadas/INPE.

        O intervalo aceita até 7 dias; limite de retorno entre 1 e 100. Os horários
        são GMT/UTC e os CSVs são listados no portal oficial de dados abertos.
        """
        state = (estado or "").strip().upper() or None
        if state and state not in UF_CODES:
            return "Informe uma sigla de UF válida com duas letras."
        if not 1 <= limite <= 100:
            return "O limite deve estar entre 1 e 100 registros."
        try:
            rows, sources, period = await _focus_rows(state, data_inicio, data_fim, satelite)
        except ValueError as exc:
            return str(exc)
        except (OSError, urllib.error.URLError, RuntimeError, csv.Error) as exc:
            return f"Não foi possível consultar os CSVs oficiais de focos do INPE no momento. {_source_line(FOCUS_INDEX)}"
        label = f" · UF {state}" if state else ""
        label += f" · {satelite}" if satelite else ""
        selected = rows[:limite]
        if not selected:
            return f"Nenhum foco encontrado no período {period}{label}.\n{_source_line(FOCUS_INDEX)}"
        lines = [f"**Focos de fogo — {period}**{label}"]
        for row in selected:
            when = row.get("data_hora_gmt", "—") or "—"
            place = ", ".join(part for part in (row.get("municipio", "").strip(), row.get("estado", "").strip()) if part) or "local não informado"
            lines.append(
                f"• **{place}** · {when} UTC\n"
                f"  Satélite: {row.get('satelite') or '—'} · Bioma: {row.get('bioma') or '—'}\n"
                f"  Coordenadas: {row.get('lat', '—').strip()}, {row.get('lon', '—').strip()} · "
                f"Risco: {_format_number(row.get('risco_fogo'))} · FRP: {_format_number(row.get('frp'))} MW"
            )
        if len(rows) > len(selected):
            lines.append(f"Exibindo {len(selected)} de {len(rows)} focos encontrados.")
        lines.append(f"Fonte: [CSV do INPE]({sources[0]}) · [dados abertos]({FOCUS_INDEX})")
        return "\n\n".join(lines)

    @server.tool(name="dados_satelite")
    async def dados_satelite(ctx: Context) -> str:
        """Lista os satélites com detecções no CSV diário mais recente do INPE."""
        try:
            dates = await _available_focus_dates()
            if not dates:
                raise RuntimeError("sem arquivos diários")
            day = date.fromisoformat(f"{dates[-1][:4]}-{dates[-1][4:6]}-{dates[-1][6:]}")
            url, rows = await _read_focus_file(day)
        except (OSError, urllib.error.URLError, RuntimeError, csv.Error):
            return f"Não foi possível ler o arquivo diário mais recente do INPE. {_source_line(FOCUS_INDEX)}"
        names = sorted({row.get("satelite", "").strip() for row in rows if row.get("satelite", "").strip()})
        if not names:
            return f"O CSV diário mais recente ({day.isoformat()}) não contém focos com satélite identificado. {_source_line(url)}"
        entries = "\n".join(f"• {name}" for name in names)
        return f"**Satélites com focos no arquivo mais recente ({day.isoformat()})**\n{entries}\n\nLista baseada nas detecções desse CSV, não no catálogo completo de sensores. {_source_line(url)}"

    @server.tool(name="alertas_deter")
    async def alertas_deter(
        ctx: Context,
        bioma: str | None = None,
        estado: str | None = None,
        data_inicio: str | None = None,
        data_fim: str | None = None,
    ) -> str:
        """Consulta alertas públicos DETER no WFS oficial do TerraBrasilis.

        As camadas públicas/anônimas encontradas estão disponíveis para Amazônia
        e Cerrado. Por padrão, consulta os últimos 12 meses; exibe até 20 registros.
        """
        state = (estado or "").strip().upper() or None
        if state and state not in UF_CODES:
            return "Informe uma sigla de UF válida com duas letras."
        key = _normalize((bioma or "").replace(" ", "_")) if bioma else ""
        if key in {"amazon", "amazonia_legal", "amazonas"}:
            key = "amazonia"
        if key and key not in DETER_LAYERS:
            return "As camadas públicas DETER do MCP estão disponíveis para Amazônia e Cerrado."
        try:
            end = _parse_date(data_fim, "data_fim") or date.today()
            start = _parse_date(data_inicio, "data_inicio") or (end - timedelta(days=365))
        except ValueError as exc:
            return str(exc)
        if start > end:
            return "data_inicio não pode ser posterior a data_fim."
        if (end - start).days > 365:
            return "O intervalo máximo para DETER é de 366 dias."
        layers = [DETER_LAYERS[key]] if key else list(DETER_LAYERS.values())
        payloads = []
        try:
            for layer, title in layers:
                filters = [f"view_date BETWEEN {_cql_literal(start.isoformat())} AND {_cql_literal(end.isoformat())}"]
                if state:
                    filters.append(f"uf={_cql_literal(state)}")
                params = {
                    "service": "WFS", "version": "2.0.0", "request": "GetFeature",
                    "typeNames": layer, "outputFormat": "application/json", "count": PAGE_COUNT,
                    "sortBy": "view_date D", "propertyName": "gid,view_date,municipality,uf,classname,areamunkm,satellite",
                    "CQL_FILTER": " AND ".join(filters),
                }
                data = await _wfs_json(params)
                payloads.append((title, data))
        except (OSError, urllib.error.URLError, json.JSONDecodeError, RuntimeError):
            return f"O serviço WFS DETER do TerraBrasilis falhou nesta consulta. {_source_line(TERRABRASILIS_PAGE)}"
        items = []
        total = 0
        for title, data in payloads:
            features = data.get("features", [])
            total += int(data.get("totalFeatures") or data.get("numberMatched") or len(features))
            for feature in features:
                properties = feature.get("properties") or {}
                items.append((title, properties))
        items.sort(key=lambda item: str(item[1].get("view_date") or ""), reverse=True)
        shown = items[:PAGE_COUNT]
        if not shown:
            return f"Nenhum alerta DETER público foi retornado entre {start} e {end}{f' · UF {state}' if state else ''}.\n{_source_line(DETER_PAGE)}"
        lines = [f"**Alertas DETER públicos — {start} a {end}**{f' · UF {state}' if state else ''}"]
        for title, item in shown:
            lines.append(
                f"• **{item.get('municipality') or 'Município não informado'} / {item.get('uf') or '—'}** · "
                f"{item.get('view_date') or 'data não informada'} · {item.get('classname') or 'classe não informada'}\n"
                f"  Área municipal do aviso: {_format_number(item.get('areamunkm'))} km² · "
                f"Satélite: {item.get('satellite') or '—'} · {title}"
            )
        lines.append(f"Exibindo {len(shown)} de {total} feições correspondentes; a camada pública é anônima e pode não refletir alertas de acesso restrito.")
        lines.append(_source_line(DETER_PAGE))
        return "\n\n".join(lines)

    @server.tool(name="consultar_desmatamento")
    async def consultar_desmatamento(
        ctx: Context,
        bioma: str | None = None,
        estado: str | None = None,
        ano: int | None = None,
    ) -> str:
        """Consulta PRODES anual pelo WFS oficial e agrega área por UF e classe.

        A fonte pública contém polígonos estaduais; não fornece o recorte municipal
        usado pela antiga descrição da tool. O ano padrão é o último ano completo.
        """
        state = (estado or "").strip().upper() or None
        if state and state not in UF_CODES:
            return "Informe uma sigla de UF válida com duas letras."
        key = _normalize((bioma or "").replace(" ", "_")) if bioma else ""
        if key in {"amazon", "amazonas"}:
            key = "amazonia"
        if key and key not in PRODES_LAYERS:
            return "Bioma inválido. Use Amazônia, Cerrado, Caatinga, Mata Atlântica, Pampa ou Pantanal."
        selected = [PRODES_LAYERS[key]] if key else list(PRODES_LAYERS.values())
        year = ano if ano is not None else (date.today().year - 1)
        if not 1988 <= year <= date.today().year:
            return "Informe um ano entre 1988 e o ano atual."
        summaries: dict[tuple[str, str, str], float] = defaultdict(float)
        total_features = 0
        truncated = False
        try:
            for layer, title in selected:
                filters = [f"year={year}"]
                if state:
                    filters.append(_state_filter(state, "state"))
                params = {
                    "service": "WFS", "version": "2.0.0", "request": "GetFeature",
                    "typeNames": layer, "outputFormat": "application/json", "count": MAX_WFS_FEATURES,
                    "propertyName": "fid,year,state,area_km,main_class",
                    "CQL_FILTER": " AND ".join(filters),
                }
                data = await _wfs_json(params)
                features = data.get("features", [])
                matched = int(data.get("totalFeatures") or data.get("numberMatched") or len(features))
                total_features += matched
                if matched > len(features):
                    truncated = True
                for feature in features:
                    properties = feature.get("properties") or {}
                    state_name = str(properties.get("state") or "—").strip()
                    class_name = str(properties.get("main_class") or "Desmatamento").strip().upper()
                    summaries[(title, state_name, class_name)] += float(properties.get("area_km") or 0)
        except (OSError, urllib.error.URLError, json.JSONDecodeError, RuntimeError, ValueError):
            return f"O serviço WFS PRODES do TerraBrasilis falhou nesta consulta. {_source_line(PRODES_PAGE)}"
        if not summaries:
            filter_label = f" · UF {state}" if state else ""
            return f"Nenhum polígono PRODES foi retornado para {year}{filter_label}. Confira se o ano já foi publicado.\n{_source_line(PRODES_PAGE)}"
        sorted_rows = sorted(summaries.items(), key=lambda item: item[1], reverse=True)
        visible = sorted_rows[:24]
        title = selected[0][1] if len(selected) == 1 else "biomas consultados"
        lines = [f"**PRODES — {title} · {year}**{f' · UF {state}' if state else ''}"]
        for (biome_name, state_name, class_name), area in visible:
            lines.append(f"• **{state_name}** · {biome_name} · {class_name}: {_format_number(area)} km²")
        total_area = sum(summaries.values())
        lines.append(f"Área somada: {_format_number(total_area)} km² · {total_features} feições")
        if len(sorted_rows) > len(visible):
            lines.append(f"Exibindo os {len(visible)} maiores grupos de {len(sorted_rows)}.")
        if truncated:
            lines.append("A resposta foi truncada pelo limite de 100.000 feições; a área somada é parcial.")
        lines.append("O serviço publica geometrias/áreas por UF, não totais municipais.")
        lines.append(_source_line(PRODES_PAGE))
        return "\n\n".join(lines)
