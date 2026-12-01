"""Queries the current public S2ID disaster records for Hermes/Telegram."""

from __future__ import annotations

import asyncio
import csv
import os
import tempfile
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

from fastmcp import Context


DATA_URL = (
    "https://atlasdigital.mdr.gov.br/arquivos/2026/"
    "BD_Atlas_1991_2025_v1.1_2026.08.06_Consolidado.csv"
)
DATA_SOURCE = "https://dados.gov.br/dados/conjuntos-dados/1aabd419-5677-4fa2-a0e3-a1a3e1a42234"
ATLAS_SOURCE = "https://atlasdigital.mdr.gov.br/paginas/downloads.xhtml"
CACHE_PATH = Path("/var/lib/mcp-brasil/datasets/defesa_civil_s2id_1991_2025.csv")
MIN_YEAR = 1991
MAX_YEAR = 2025
DEFAULT_START_YEAR = 2021
_cache_lock = asyncio.Lock()
_UF_CODES = set("AC AL AP AM BA CE DF ES GO MA MT MS MG PA PB PR PE PI RJ RN RS RO RR SC SP SE TO".split())
_DISASTER_ALIASES = {
    "alagamento": "inundac", "alagamentos": "inundac", "enchente": "inundac",
    "enchentes": "inundac", "inundacao": "inundac", "inundacoes": "inundac",
    "deslizamento": "movimento de massa", "deslizamentos": "movimento de massa",
    "deslizamento de terra": "movimento de massa",
}


def _fold(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _download_dataset() -> None:
    if CACHE_PATH.is_file() and CACHE_PATH.stat().st_size > 50_000_000:
        return
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(DATA_URL, headers={"User-Agent": "MCP-Brasil-Defesa-Civil/1.0"})
    temp_path = None
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            content_length = int(response.headers.get("Content-Length") or 0)
            if content_length and content_length < 50_000_000:
                raise RuntimeError("O arquivo recebido é menor que a base esperada do Atlas S2ID.")
            with tempfile.NamedTemporaryFile(dir=CACHE_PATH.parent, suffix=".part", delete=False) as target:
                temp_path = Path(target.name)
                while chunk := response.read(1024 * 1024):
                    target.write(chunk)
        if temp_path.stat().st_size < 50_000_000:
            raise RuntimeError("Download incompleto da base pública do S2ID.")
        os.replace(temp_path, CACHE_PATH)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


async def _ensure_dataset() -> None:
    async with _cache_lock:
        await asyncio.to_thread(_download_dataset)


def _number(value: str | None) -> int:
    try:
        return int(round(float((value or "").replace(",", "."))))
    except ValueError:
        return 0


def _fetch_aggregates(
    ano_inicio: int,
    ano_fim: int,
    uf: str | None,
    municipio: str | None,
    desastre: str | None,
) -> tuple[tuple, list[tuple], list[tuple]]:
    records = 0
    protocols: set[str] = set()
    municipalities: set[str] = set()
    impact_columns = (
        "DH_MORTOS", "DH_FERIDOS", "DH_ENFERMOS", "DH_DESABRIGADOS",
        "DH_DESALOJADOS", "DH_DESAPARECIDOS", "DH_total_danos_humanos_diretos",
    )
    impacts = dict.fromkeys(impact_columns, 0)
    disasters: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    place_filter = _fold(municipio) if municipio else None
    disaster_filter = _fold(desastre) if desastre else None
    disaster_filter = _DISASTER_ALIASES.get(disaster_filter, disaster_filter)
    with CACHE_PATH.open("r", encoding="cp1252", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            try:
                year = int(row.get("Data_Evento", "")[-4:])
            except ValueError:
                continue
            if not ano_inicio <= year <= ano_fim:
                continue
            if uf and row.get("Sigla_UF", "").upper() != uf:
                continue
            place = row.get("Nome_Municipio", "")
            if place_filter and place_filter not in _fold(place):
                continue
            kind = row.get("descricao_tipologia", "")
            if disaster_filter and disaster_filter not in _fold(kind):
                continue
            records += 1
            if protocol := row.get("Protocolo_S2iD", "").strip():
                protocols.add(protocol)
            if code := row.get("Cod_IBGE_Mun", "").strip():
                municipalities.add(code)
            if kind:
                disasters[kind] += 1
            if status := row.get("Status", "").strip():
                statuses[status] += 1
            for column in impact_columns:
                impacts[column] += _number(row.get(column))
    summary = (
        records, len(protocols), len(municipalities),
        *(impacts[column] for column in impact_columns),
    )
    return summary, disasters.most_common(5), statuses.most_common(4)


def _integer(value: object) -> int:
    return int(round(float(value or 0)))


def _format_results(
    summary: tuple,
    disasters: list[tuple],
    statuses: list[tuple],
    ano_inicio: int,
    ano_fim: int,
    uf: str | None,
    municipio: str | None,
) -> str:
    records, protocols, municipalities, deaths, injured, sick, displaced, homeless, missing, affected = summary
    location = municipio.title() if municipio else (uf or "Brasil")
    lines = [f"**Defesa Civil · S2ID — {location} · {ano_inicio}–{ano_fim}**"]
    if not records:
        lines.append("Nenhum registro correspondente na base consultada.")
    else:
        lines.extend([
            f"• Registros: {records:,} · protocolos: {protocols:,} · municípios: {municipalities:,}".replace(",", "."),
            f"• Danos humanos informados: {_integer(affected):,} pessoas".replace(",", "."),
            f"• Mortos: {_integer(deaths):,} · feridos: {_integer(injured):,} · enfermos: {_integer(sick):,}".replace(",", "."),
            f"• Desabrigados: {_integer(homeless):,} · desalojados: {_integer(displaced):,} · desaparecidos: {_integer(missing):,}".replace(",", "."),
        ])
        if disasters:
            lines.append("• Tipos mais registrados: " + "; ".join(f"{name} ({count:,})".replace(",", ".") for name, count in disasters))
        if statuses:
            lines.append("• Situação no S2ID: " + "; ".join(f"{status} ({count:,})".replace(",", ".") for status, count in statuses))
    lines.append(f"Fonte: [S2ID / MIDR — dados informados]({DATA_SOURCE}) · [Atlas e downloads]({ATLAS_SOURCE})")
    lines.append("Base histórica consolidada até 2025; danos e reconhecimentos são informados no S2ID por estados e municípios.")
    return "\n".join(lines)


def register_defesa_civil_tools(mcp) -> None:
    @mcp.tool(name="defesa_civil_consultar_desastres_s2id")
    async def consultar_desastres_s2id(
        ctx: Context,
        ano_inicio: int | None = None,
        ano_fim: int | None = None,
        uf: str | None = None,
        municipio: str | None = None,
        desastre: str | None = None,
    ) -> str:
        """Resume dados informados de desastres no S2ID por período, UF, município e tipologia.

        Por padrão, usa os cinco anos mais recentes da base (2021–2025). Não consulta
        alertas vigentes nem substitui comunicados oficiais de emergência.
        """
        start = ano_inicio if ano_inicio is not None else (ano_fim - 4 if ano_fim is not None else DEFAULT_START_YEAR)
        end = ano_fim if ano_fim is not None else MAX_YEAR
        state = (uf or "").strip().upper() or None
        place = (municipio or "").strip() or None
        event = (desastre or "").strip() or None
        if start < MIN_YEAR or end > MAX_YEAR or start > end:
            return f"Informe anos entre {MIN_YEAR} e {MAX_YEAR}, com ano_inicio ≤ ano_fim."
        if state and state not in _UF_CODES:
            return "Informe uma sigla de UF válida (ex.: MG, RS, SP)."
        if place and len(place) < 2:
            return "Informe pelo menos duas letras para filtrar o município."
        if event and len(event) < 3:
            return "Informe pelo menos três letras para filtrar o tipo de desastre."
        await ctx.info(f"Consultando base S2ID {start}–{end}...")
        try:
            await _ensure_dataset()
            values = await asyncio.to_thread(_fetch_aggregates, start, end, state, place, event)
        except (OSError, RuntimeError, csv.Error, ValueError) as exc:
            return f"Não consegui consultar a base pública do S2ID. Fonte: [Dados Abertos do MIDR]({DATA_SOURCE}). Detalhe: {type(exc).__name__}."
        return _format_results(*values, start, end, state, place)
