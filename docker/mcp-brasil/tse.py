"""TSE: resultados pelo CDN oficial e candidaturas pelos arquivos abertos."""

from __future__ import annotations

import _http
from _background import preparar
from _compat import ParametroInvalido, feature_server, replace_tools
from _format import rodape
import re
import asyncio
import csv
import io
import tempfile
import time
import unicodedata
import zipfile
from pathlib import Path
from urllib.error import URLError

from typing import Annotated

from fastmcp import Context
from pydantic import Field
from mcp_brasil.data.tse import client as tse_client, tools as tse_tools
from mcp_brasil.data.tse.constants import CARGO_CODES_CDN, ELEICOES_CDN, RESULTADOS_CDN_BASE, UFS_BRASIL

# DivulgaCand is currently returning HTTP 403 from the MCP runtime. Keep result
# queries on the TSE's public results CDN, whose active config publishes the
# election/cycle IDs and unified JSON files. The pinned upstream client still
# calls the retired `dados-simplificados/*-r.json` route for aggregate results.
_TSE_CONFIG: dict | None = None

_TSE_CONFIG_LOADED_AT = 0.0

_TSE_CONFIG_LOCK = asyncio.Lock()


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
    payload = _http.get_bytes(archive_url, timeout=45, max_bytes=50_000_000, headers={"Accept": "application/zip"})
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
    _http.download(url, cache_path, timeout=90, max_bytes=100_000_000, headers={"Accept": "application/zip"})
    if not zipfile.is_zipfile(cache_path):
        cache_path.unlink(missing_ok=True)
        raise ValueError("O TSE não retornou um ZIP de candidaturas válido.")
    return str(cache_path)

async def _tse_candidate_archive(ano: int) -> str:
    if ano not in {2022, 2024, 2026}:
        raise ParametroInvalido(f"O fallback de candidaturas está disponível para 2022, 2024 e 2026; consulte o catálogo oficial para {ano}.")
    return await preparar(f"tse-candidaturas-{ano}", f"de candidaturas TSE {ano}", lambda: _tse_download_candidate_zip(ano))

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
                raise ParametroInvalido(f"Não consegui mapear o código TSE {municipio} para uma UF; informe um município válido.")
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


def install(mcp) -> None:
    tse_server = feature_server("tse")
    if tse_server is None:
        return

    replace_tools(tse_server, "tse", (
        "anos_eleitorais", "listar_eleicoes", "listar_eleicoes_suplementares",
        "listar_estados_suplementares", "listar_cargos", "listar_municipios_eleitorais",
        "listar_candidatos", "buscar_candidato", "consultar_prestacao_contas",
        "resultado_nacional", "resultado_por_estado", "resultado_por_municipio",
        "mapa_resultado_estados", "apuracao_status", "resultado_eleicao",
    ))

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

    @tse_server.tool(name="listar_candidatos")
    async def tse_listar_candidatos(
        ano: Annotated[int, Field(description="Ano da eleição: 2022, 2024 ou 2026.")],
        municipio: Annotated[int, Field(description="Código TSE do município (5 dígitos); para cargos estaduais, qualquer município da UF.")],
        eleicao_id: Annotated[int, Field(description="Código do pleito no TSE (veja tse_listar_eleicoes).")],
        cargo: Annotated[int, Field(description="Código do cargo (1 presidente, 3 governador, 5 senador, 6 dep. federal, 7 dep. estadual, 11 prefeito, 13 vereador).")],
        pagina: Annotated[int, Field(description="Página de 30 candidaturas, em ordem alfabética do nome de urna.")] = 1,
    ) -> str:
        """Lista candidaturas do arquivo oficial do TSE por ano, município/UF e cargo."""
        records, total = await _tse_candidate_query(ano, municipio, eleicao_id, cargo)
        if not records:
            return f"Nenhuma candidatura corresponde ao ano, município e cargo informados.{_tse_candidate_source(ano)}"
        pagina = max(pagina, 1)
        ordered = sorted(records, key=lambda item: item.get("NM_URNA_CANDIDATO", ""))
        start = (pagina - 1) * 30
        page = ordered[start:start + 30]
        lines = [f"**Candidatos — {records[0].get('DS_CARGO') or cargo} {ano}** ({total})"]
        for index, row in enumerate(page, start + 1):
            status = _tse_candidate_field(row, "DS_SITUACAO_CANDIDATURA")
            status_text = f" · {status}" if status != "—" else ""
            lines.append(f"{index}. **{row.get('NM_URNA_CANDIDATO') or '—'}** · nº {row.get('NR_CANDIDATO') or '—'} · {row.get('SG_PARTIDO') or '—'}{status_text} · ID {row.get('SQ_CANDIDATO')}")
        if not page:
            lines.append(f"A página {pagina} está vazia.")
        if start + 30 < len(ordered):
            lines.append(rodape(start + len(page), total, f"pagina={pagina + 1}"))
        elif total > len(ordered):
            lines.append(f"Leitura limitada às primeiras {len(ordered)} candidaturas do arquivo; filtre por cargo ou município.")
        return "\n".join(lines) + _tse_candidate_source(ano)

    @tse_server.tool(name="buscar_candidato")
    async def tse_buscar_candidato(ano: int, municipio: int, eleicao_id: int, candidato_id: int) -> str:
        """Consulta ficha pública do candidato por SQ_CANDIDATO no arquivo oficial do TSE."""
        records, _ = await _tse_candidate_query(ano, municipio, eleicao_id, 0, candidato_id)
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
