"""Farmácia Popular: lista oficial de participantes do Ministério da Saúde.

A participação no PFPB não equivale a um tipo de estabelecimento CNES. A
planilha oficial é lida e mantida em memória por 6 horas; a lista de
municípios do IBGE fica em cache por uma semana (`_geo.py`).
"""

from __future__ import annotations

import asyncio
import io
import time
from typing import Annotated

from fastmcp import Context
from pydantic import Field

import _http
from _compat import feature_server, replace_tools
from _format import fonte, rodape
from _geo import dobrar, municipio_por_codigo, uf_sigla

PFPB_URL = "https://www.gov.br/saude/pt-br/composicao/sectics/farmacia-popular/publicacoes/farmacias-participante-do-programa-farmacia-popular/%40%40download/file"
PFPB_PAGE = "https://www.gov.br/saude/pt-br/composicao/sectics/farmacia-popular/publicacoes/farmacias-participante-do-programa-farmacia-popular/view"
_TTL = 6 * 3600
_MAX_PAGINA = 20

_rows: list[tuple[str, ...]] | None = None
_updated = ""
_loaded_at = 0.0
_lock = asyncio.Lock()


def _load_workbook() -> tuple[list[tuple[str, ...]], str]:
    from openpyxl import load_workbook

    content = _http.get_bytes(PFPB_URL, timeout=60, max_bytes=50_000_000)
    workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    sheet = workbook.active
    updated = str(sheet.cell(row=3, column=1).value or "").replace("Data :", "").strip()
    rows = list(sheet.iter_rows(min_row=5, values_only=True))
    workbook.close()
    return [tuple(str(value or "").strip() for value in row[:6]) for row in rows if any(row[:6])], updated


async def _data() -> list[tuple[str, ...]]:
    global _rows, _updated, _loaded_at
    async with _lock:
        if _rows is None or time.time() - _loaded_at > _TTL:
            _rows, _updated = await asyncio.to_thread(_load_workbook)
            _loaded_at = time.time()
    return _rows


async def filtrar(codigo_municipio=None, codigo_uf=None, municipio=None) -> list[tuple[str, ...]]:
    nome, uf = municipio, uf_sigla(codigo_uf)
    if codigo_municipio:
        encontrado, uf_encontrada = await municipio_por_codigo(codigo_municipio)
        nome, uf = encontrado or nome, uf_encontrada or uf
        if encontrado is None:
            return []
    rows = await _data()
    alvo_nome, alvo_uf = dobrar(nome), dobrar(uf)
    return [row for row in rows if (not nome or dobrar(row[4]) == alvo_nome) and (not uf or dobrar(row[5]) == alvo_uf)]


async def formatar(codigo_municipio=None, codigo_uf=None, municipio=None, limit=10, offset=0) -> str:
    if not (codigo_uf or municipio or codigo_municipio):
        return "Informe codigo_municipio, municipio ou codigo_uf para filtrar os participantes do Farmácia Popular."
    rows = await filtrar(codigo_municipio, codigo_uf, municipio)
    if not rows:
        return ("Nenhuma farmácia participante consta na lista oficial para os filtros informados "
                f"(lista atualizada periodicamente).\n{fonte(PFPB_PAGE)}")
    limit = min(max(limit, 1), _MAX_PAGINA)
    offset = max(offset, 0)
    page = rows[offset:offset + limit]
    lines = [f"**Farmácia Popular** · {len(rows)} participante(s) · lista de {_updated or 'data não informada'}"]
    for cnpj, razao, endereco, bairro, cidade, estado in page:
        lines.append(f"• **{razao}** · CNPJ {cnpj}\n  {endereco}{', ' + bairro if bairro else ''} · {cidade}/{estado}")
    if not page:
        lines.append(f"Nenhum item a partir de offset={offset}.")
    if offset + limit < len(rows):
        lines.append(rodape(offset + len(page), len(rows), f"offset={offset + limit}"))
    lines.append(fonte(PFPB_PAGE))
    return "\n".join(lines)


def install(mcp) -> None:
    server = feature_server("farmacia_popular")
    if server is None:
        return
    replace_tools(server, "farmacia_popular", ("buscar_farmacias", "farmacia_mais_proxima"))

    @server.tool(name="buscar_farmacias")
    async def buscar_farmacias(
        ctx: Context,
        codigo_municipio: Annotated[str | None, Field(description="Código IBGE do município (7 dígitos) ou CNES (6).")] = None,
        codigo_uf: Annotated[str | None, Field(description="UF: sigla (RJ) ou código IBGE (33).")] = None,
        limit: Annotated[int, Field(description=f"Itens por página (1 a {_MAX_PAGINA}).")] = 10,
        offset: Annotated[int, Field(description="Itens a pular; use o valor de 'Próxima página'.")] = 0,
        municipio: Annotated[str | None, Field(description="Nome do município, alternativa ao código.")] = None,
    ) -> str:
        """Lista farmácias participantes do Farmácia Popular pela planilha oficial do Ministério da Saúde."""
        return await formatar(codigo_municipio, codigo_uf, municipio, limit, offset)

    @server.tool(name="farmacia_mais_proxima")
    async def farmacia_mais_proxima(
        ctx: Context,
        codigo_municipio: Annotated[str, Field(description="Código IBGE do município (7 dígitos) ou CNES (6).")],
        limit: Annotated[int, Field(description=f"Itens por página (1 a {_MAX_PAGINA}).")] = 10,
    ) -> str:
        """Lista farmácias do Farmácia Popular no município (a lista oficial não tem coordenadas para ordenar por distância)."""
        return await formatar(codigo_municipio=codigo_municipio, limit=limit)
