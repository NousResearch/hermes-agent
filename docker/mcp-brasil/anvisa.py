"""Local ANVISA medicine registry adapter backed by the official open dataset.

The upstream Bulário search API is protected by a WAF in some environments.
This adapter uses ANVISA's public CSV registry for product and registration
queries while keeping the upstream MCP tool names and argument shapes.
"""

from __future__ import annotations

import csv
import os
import re
import sqlite3
import tempfile
import time
import unicodedata
from pathlib import Path

import _http
from _background import BasePreparando, preparar
from _compat import feature_server, log, replace_tools

SOURCE_URL = "https://dados.anvisa.gov.br/dados/DADOS_ABERTOS_MEDICAMENTOS.csv"
SOURCE_PAGE = "https://dados.anvisa.gov.br/dados/"
LEAFLET_PAGE = "https://consultas.anvisa.gov.br/#/bulario/"
REFRESH_SECONDS = 24 * 60 * 60
PAGE_SIZE = 10
_last_refresh_attempt = 0.0


def _cache_path() -> Path:
    root = Path(os.environ.get("MCP_BRASIL_DATASET_CACHE_DIR", "/var/lib/mcp-brasil/datasets"))
    return root / "anvisa" / "medicamentos.sqlite3"


def _download_file(destination: Path) -> None:
    _http.download(SOURCE_URL, destination, timeout=90, min_bytes=1_000_000)


def _build_cache(database: Path) -> None:
    database.parent.mkdir(parents=True, exist_ok=True)
    csv_fd, csv_name = tempfile.mkstemp(prefix="anvisa-", suffix=".csv", dir=database.parent)
    os.close(csv_fd)
    db_tmp = database.with_name(f".{database.name}.{os.getpid()}.tmp")
    try:
        _download_file(Path(csv_name))
        connection = sqlite3.connect(db_tmp)
        try:
            with open(csv_name, encoding="cp1252", newline="") as source:
                reader = csv.DictReader(source, delimiter=";")
                columns = set(reader.fieldnames or ())
            required = {
                "NOME_PRODUTO", "CATEGORIA_REGULATORIA", "NUMERO_REGISTRO_PRODUTO",
                "NUMERO_PROCESSO", "EMPRESA_DETENTORA_REGISTRO", "SITUACAO_REGISTRO",
                "PRINCIPIO_ATIVO", "DATA_VENCIMENTO_REGISTRO", "CLASSE_TERAPEUTICA",
            }
            if not required.issubset(columns):
                raise ValueError("O CSV oficial da ANVISA não contém as colunas esperadas.")
            connection.execute(
                "CREATE TABLE medicamentos ("
                "NOME_PRODUTO TEXT, PRINCIPIO_ATIVO TEXT, CATEGORIA_REGULATORIA TEXT, "
                "NUMERO_REGISTRO_PRODUTO TEXT, SITUACAO_REGISTRO TEXT, "
                "EMPRESA_DETENTORA_REGISTRO TEXT, DATA_VENCIMENTO_REGISTRO TEXT, "
                "NUMERO_PROCESSO TEXT, CLASSE_TERAPEUTICA TEXT)"
            )
            insert = (
                "INSERT INTO medicamentos VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            )
            with open(csv_name, encoding="cp1252", newline="") as source:
                reader = csv.DictReader(source, delimiter=";")
                batch = []
                for row in reader:
                    batch.append(tuple(row.get(column, "") for column in (
                        "NOME_PRODUTO", "PRINCIPIO_ATIVO", "CATEGORIA_REGULATORIA",
                        "NUMERO_REGISTRO_PRODUTO", "SITUACAO_REGISTRO",
                        "EMPRESA_DETENTORA_REGISTRO", "DATA_VENCIMENTO_REGISTRO",
                        "NUMERO_PROCESSO", "CLASSE_TERAPEUTICA",
                    )))
                    if len(batch) >= 2000:
                        connection.executemany(insert, batch)
                        batch.clear()
                if batch:
                    connection.executemany(insert, batch)
            connection.execute("CREATE INDEX idx_anvisa_nome ON medicamentos(NOME_PRODUTO)")
            connection.execute("CREATE INDEX idx_anvisa_ativo ON medicamentos(PRINCIPIO_ATIVO)")
            connection.execute("CREATE INDEX idx_anvisa_empresa ON medicamentos(EMPRESA_DETENTORA_REGISTRO)")
            connection.commit()
        finally:
            connection.close()
        os.replace(db_tmp, database)
    finally:
        Path(csv_name).unlink(missing_ok=True)
        db_tmp.unlink(missing_ok=True)


async def _ensure_cache() -> Path:
    """Base SQLite local; atualização diária em segundo plano.

    Com base existente (mesmo vencida), responde na hora e atualiza em
    paralelo, no máximo uma tentativa por hora. Sem base, inicia o download e,
    se não terminar em ~20 s, avisa que a base está sendo preparada.
    """
    global _last_refresh_attempt
    database = _cache_path()
    if database.exists() and time.time() - database.stat().st_mtime <= REFRESH_SECONDS:
        return database
    if database.exists():
        if time.time() - _last_refresh_attempt > 3600:
            _last_refresh_attempt = time.time()
            try:
                await preparar("anvisa", "de medicamentos da ANVISA", lambda: _build_cache(database), espera=0.1)
            except BasePreparando:
                pass
            except Exception as exc:  # noqa: BLE001 - mantém a base anterior
                log.warning("Atualização da base ANVISA falhou; usando a versão anterior: %s", exc)
        return database
    await preparar("anvisa", "de medicamentos da ANVISA", lambda: _build_cache(database))
    return database


def _clean(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _fold(value: object) -> str:
    text = unicodedata.normalize("NFKD", _clean(value).casefold())
    return "".join(character for character in text if not unicodedata.combining(character))


def _like(value: str) -> str:
    return "%" + _clean(value).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def _expiry(value: object) -> str:
    text = _clean(value)
    return f"{text[:2]}/{text[2:]}" if len(text) == 6 and text.isdigit() else text


def _format_rows(title: str, rows: list[tuple], page: int, total: int) -> str:
    lines = [f"**{title}**"]
    for row in rows:
        name, ingredient, category, registration, status, company, expiry = map(_clean, row)
        expiry = _expiry(expiry)
        lines.append(
            f"• **{name or 'Produto sem nome'}** — {category or 'categoria não informada'}\n"
            f"  Princípio ativo: {ingredient or '—'} · Registro: {registration or '—'}\n"
            f"  Situação: {status or 'não informada'} · Detentora: {company or '—'}"
            f"{f' · Validade: {expiry}' if expiry else ''}"
        )
    if not rows:
        lines.append("Nenhum registro correspondente foi encontrado na base consultada.")
    else:
        first = (page - 1) * PAGE_SIZE + 1
        lines.append(f"Resultados {first}–{first + len(rows) - 1} de {total} · Página {page}.")
    lines.append(f"Fonte: [Dados abertos da ANVISA]({SOURCE_PAGE}) · [CSV de medicamentos]({SOURCE_URL})")
    return "\n\n".join(lines)


async def _query(
    field: str, value: str, page: int = 1, *, category: str | None = None,
) -> tuple[str, list[tuple], int]:
    if page < 1:
        return "A página deve ser maior que zero.", [], 0
    if field not in {
        "NOME_PRODUTO", "PRINCIPIO_ATIVO", "EMPRESA_DETENTORA_REGISTRO",
        "CATEGORIA_REGULATORIA",
    }:
        raise ValueError("Campo de consulta não permitido.")
    database = await _ensure_cache()
    conditions = [f"fold({field}) LIKE fold(?) ESCAPE '\\'"]
    parameters: list[str | int] = [_like(value)]
    if category:
        conditions.append("fold(CATEGORIA_REGULATORIA) LIKE fold(?) ESCAPE '\\'")
        parameters.append(_like(category))
    where = " AND ".join(conditions)
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    connection.create_function("fold", 1, _fold, deterministic=True)
    try:
        distinct = (
            "SELECT DISTINCT NOME_PRODUTO, PRINCIPIO_ATIVO, CATEGORIA_REGULATORIA, "
            "NUMERO_REGISTRO_PRODUTO, SITUACAO_REGISTRO, EMPRESA_DETENTORA_REGISTRO, "
            "DATA_VENCIMENTO_REGISTRO FROM medicamentos "
            f"WHERE {where}"
        )
        total = connection.execute(f"SELECT count(*) FROM ({distinct})", parameters).fetchone()[0]
        rows = connection.execute(
            f"SELECT * FROM ({distinct}) ORDER BY NOME_PRODUTO LIMIT ? OFFSET ?",
            [*parameters, PAGE_SIZE, (page - 1) * PAGE_SIZE],
        ).fetchall()
    finally:
        connection.close()
    return _format_rows(value, rows, page, total), rows, total


def install(mcp) -> None:
    """Substitui as ferramentas ANVISA dependentes do WAF, mantendo nomes e argumentos."""
    server = feature_server("anvisa")
    if server is None:
        return
    replace_tools(server, "anvisa", (
        "buscar_medicamento", "buscar_por_principio_ativo", "consultar_bula",
        "listar_categorias", "informacoes_bula", "buscar_por_categoria",
        "buscar_genericos", "verificar_registro", "buscar_por_empresa",
        "resumo_regulatorio",
    ))

    @server.tool(name="buscar_medicamento")
    async def buscar_medicamento(nome: str, pagina: int = 1) -> str:
        """Busca medicamentos pelo nome na base oficial aberta da ANVISA."""
        result, _, _ = await _query("NOME_PRODUTO", nome, pagina)
        return result

    @server.tool(name="buscar_por_principio_ativo")
    async def buscar_por_principio_ativo(principio_ativo: str, pagina: int = 1) -> str:
        """Busca registros de medicamentos por princípio ativo na base da ANVISA."""
        result, _, _ = await _query("PRINCIPIO_ATIVO", principio_ativo, pagina)
        return result

    @server.tool(name="consultar_bula")
    async def consultar_bula(numero_processo: str) -> str:
        """Informa a página oficial de bulas; a base aberta de registro não contém PDFs."""
        process = _clean(numero_processo)
        if not process:
            return "Informe o número do processo ANVISA."
        return (
            f"A consulta de bulas por processo ({process}) não está disponível neste MCP no momento. "
            f"Consulte o [Bulário Eletrônico da ANVISA]({LEAFLET_PAGE}). A base aberta usada nas demais "
            f"consultas não publica os links dos PDFs.\nFonte: [ANVISA]({LEAFLET_PAGE})"
        )

    @server.tool(name="listar_categorias")
    async def listar_categorias() -> str:
        """Lista as categorias regulatórias encontradas no cadastro aberto de medicamentos."""
        database = await _ensure_cache()
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        connection.create_function("fold", 1, _fold, deterministic=True)
        try:
            rows = connection.execute(
                "SELECT DISTINCT CATEGORIA_REGULATORIA FROM medicamentos "
                "WHERE coalesce(trim(CATEGORIA_REGULATORIA), '') <> '' ORDER BY 1"
            ).fetchall()
        finally:
            connection.close()
        return "**Categorias regulatórias ANVISA**\n" + "\n".join(f"• {_clean(row[0])}" for row in rows) + f"\n\nFonte: [ANVISA]({SOURCE_PAGE})"

    @server.tool(name="informacoes_bula")
    async def informacoes_bula() -> str:
        """Informa onde consultar bulas aprovadas pela ANVISA."""
        return f"Consulte a bula aprovada no [Bulário Eletrônico da ANVISA]({LEAFLET_PAGE}). A base de registro usada por este MCP contém dados cadastrais, sem os PDFs das bulas."

    @server.tool(name="buscar_por_categoria")
    async def buscar_por_categoria(categoria: str, nome: str | None = None, pagina: int = 1) -> str:
        """Busca medicamentos por categoria, opcionalmente combinada com o nome."""
        value = nome or ""
        if value:
            result, _, _ = await _query("NOME_PRODUTO", value, pagina, category=categoria)
            return result
        result, _, _ = await _query("CATEGORIA_REGULATORIA", categoria, pagina)
        return result

    @server.tool(name="buscar_genericos")
    async def buscar_genericos(nome: str, pagina: int = 1) -> str:
        """Busca medicamentos da categoria Genérico pelo nome ou princípio ativo."""
        result, rows, total = await _query("NOME_PRODUTO", nome, pagina, category="Genérico")
        if total == 0:
            result, rows, total = await _query("PRINCIPIO_ATIVO", nome, pagina, category="Genérico")
        return _format_rows(f"Genéricos relacionados a {nome}", rows, pagina, total)

    @server.tool(name="verificar_registro")
    async def verificar_registro(nome: str) -> str:
        """Verifica a situação cadastral do medicamento nos registros abertos da ANVISA."""
        _, rows, total = await _query("NOME_PRODUTO", nome, 1)
        if not total:
            return f"Nenhum produto com nome correspondente a **{nome}** foi localizado na base aberta da ANVISA.\nFonte: [CSV oficial]({SOURCE_URL})"
        lines = [f"**Registros encontrados para {nome}**"]
        for row in rows:
            lines.append(f"• {_clean(row[0])} — registro {_clean(row[3]) or '—'}; situação: {_clean(row[4]) or 'não informada'}; validade: {_expiry(row[6]) or '—'}")
        lines.append(f"Fonte: [Dados abertos da ANVISA]({SOURCE_URL})")
        return "\n".join(lines)

    @server.tool(name="buscar_por_empresa")
    async def buscar_por_empresa(empresa: str, pagina: int = 1) -> str:
        """Busca diretamente pela empresa detentora do registro ANVISA."""
        result, _, _ = await _query("EMPRESA_DETENTORA_REGISTRO", empresa, pagina)
        return result

    @server.tool(name="resumo_regulatorio")
    async def resumo_regulatorio(nome: str) -> str:
        """Resume cadastro, categoria, empresa e situação do registro ANVISA."""
        _, rows, total = await _query("NOME_PRODUTO", nome, 1)
        if not total:
            _, rows, total = await _query("PRINCIPIO_ATIVO", nome, 1)
        return _format_rows(f"Resumo regulatório: {nome}", rows, 1, total)
