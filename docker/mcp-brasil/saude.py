"""Saúde: estabelecimentos e urgências do CNES.

Overrides:
- `codigo_municipio` aceita o código IBGE de 7 dígitos (o CNES usa 6);
- `descricao_tipo` vem da tabela de tipos do CNES, não do turno de atendimento;
- `resumo_rede_municipal` conta só estabelecimentos do município (o upstream
  somava leitos de uma página nacional como se fossem locais);
- paginação explícita com `limit`/`offset` e rodapé indicando a próxima página.

OpenDataSUS e imunização não têm mais override local: falhas dessas APIs são
tratadas pelo middleware comum (`_guard.py`), com aviso padronizado e link.
"""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastmcp import Context
from mcp_brasil.data.saude import client as saude_client
from mcp_brasil.data.saude import constants as saude_constants
from mcp_brasil.data.saude import tools as saude_tools
from pydantic import Field

from _compat import feature_server, replace_tools
from _format import fonte, rodape

FONTE_CNES = "https://apidadosabertos.saude.gov.br/"
TIPOS_URGENCIA = {
    "42": "Unidade móvel pré-hospitalar de urgência",
    "73": "Pronto atendimento",
    "76": "Central de regulação médica das urgências",
}
_MAX_PAGINA = 20
_MAX_RESUMO_PAGINAS = 10

CodigoMunicipio = Annotated[
    str | None,
    Field(description="Código do município: IBGE com 7 dígitos (ex.: 3304557) ou CNES com 6 dígitos."),
]
CodigoUF = Annotated[str | None, Field(description="Código IBGE da UF com 2 dígitos (ex.: 33 para RJ).")]
Limite = Annotated[int, Field(description=f"Itens por página (1 a {_MAX_PAGINA}).")]
Deslocamento = Annotated[int, Field(description="Quantos itens pular; use o valor indicado em 'Próxima página'.")]

_original_parser = saude_client._parse_estabelecimento
_original_buscar = saude_client.buscar_estabelecimentos
_original_buscar_tipo = saude_client.buscar_estabelecimentos_por_tipo
_type_labels: dict | None = None


def cnes_municipio(value):
    """Converte o código IBGE de 7 dígitos no código CNES de 6 dígitos."""
    if value and str(value).isdigit() and len(str(value)) == 7:
        return str(value)[:6]
    return value


def _parse_estabelecimento(raw):
    item = _original_parser(raw)
    item.codigo_municipio = cnes_municipio(item.codigo_municipio)
    # descricao_turno_atendimento é o horário de atendimento, não o tipo da unidade.
    item.descricao_tipo = f"Tipo CNES {item.codigo_tipo}" if item.codigo_tipo else None
    return item


async def _apply_type_labels(units):
    global _type_labels
    if _type_labels is None:
        try:
            _type_labels = {item.codigo: item.descricao for item in await saude_client.listar_tipos_estabelecimento()}
        except Exception:  # noqa: BLE001 - rótulo é cosmético; mantém o código do tipo
            return units
    for unit in units:
        unit.descricao_tipo = _type_labels.get(unit.codigo_tipo) or (f"Tipo CNES {unit.codigo_tipo}" if unit.codigo_tipo else None)
    return units


async def _buscar(**kwargs):
    kwargs["codigo_municipio"] = cnes_municipio(kwargs.get("codigo_municipio"))
    return await _apply_type_labels(await _original_buscar(**kwargs))


async def _buscar_por_tipo(**kwargs):
    kwargs["codigo_municipio"] = cnes_municipio(kwargs.get("codigo_municipio"))
    return await _apply_type_labels(await _original_buscar_tipo(**kwargs))


def _linha(unidade, tipo_padrao: str) -> str:
    nome = unidade.nome_fantasia or unidade.nome_razao_social or "Unidade sem nome"
    return (f"• **{nome}** · {unidade.descricao_tipo or tipo_padrao} · CNES {unidade.codigo_cnes or '—'}\n"
            f"  {unidade.endereco or 'Endereço não informado'}")


def install(mcp) -> None:
    saude_client._parse_estabelecimento = _parse_estabelecimento
    saude_client.buscar_estabelecimentos = _buscar
    saude_client.buscar_estabelecimentos_por_tipo = _buscar_por_tipo
    saude_constants.TIPOS_URGENCIA = TIPOS_URGENCIA
    saude_tools.TIPOS_URGENCIA = TIPOS_URGENCIA

    server = feature_server("saude")
    if server is None:
        return
    replace_tools(server, "saude", ("resumo_rede_municipal", "buscar_estabelecimentos", "buscar_urgencias"))

    @server.tool(name="buscar_estabelecimentos")
    async def buscar_estabelecimentos(
        ctx: Context,
        codigo_municipio: CodigoMunicipio = None,
        codigo_uf: CodigoUF = None,
        status: Annotated[int | None, Field(description="1 = ativos, 0 = desativados; omita para ambos.")] = None,
        limit: Limite = 10,
        offset: Deslocamento = 0,
    ) -> str:
        """Lista estabelecimentos de saúde cadastrados no CNES por município ou UF."""
        limit = min(max(limit, 1), _MAX_PAGINA)
        offset = max(offset, 0)
        unidades = await saude_client.buscar_estabelecimentos(
            codigo_municipio=codigo_municipio, codigo_uf=codigo_uf, status=status, limit=limit, offset=offset,
        )
        if not unidades:
            return f"O CNES não retornou estabelecimentos para os filtros informados.\n{fonte(FONTE_CNES)}"
        linhas = [f"**Estabelecimentos CNES** · {len(unidades)} resultado(s) a partir do item {offset + 1}"]
        linhas.extend(_linha(unidade, "tipo não informado") for unidade in unidades)
        if len(unidades) == limit:
            linhas.append(rodape(len(unidades), None, f"offset={offset + limit}"))
        linhas.append(fonte(FONTE_CNES))
        return "\n".join(linhas)

    @server.tool(name="buscar_urgencias")
    async def buscar_urgencias(
        ctx: Context,
        codigo_municipio: CodigoMunicipio = None,
        codigo_uf: CodigoUF = None,
        limit: Limite = 10,
        offset: Annotated[int, Field(description="Itens a pular em cada tipo de urgência; use o valor de 'Próxima página'.")] = 0,
    ) -> str:
        """Lista unidades de urgência no CNES (tipos 42, 73 e 76: SAMU/móvel, pronto atendimento, regulação)."""
        if not codigo_municipio and not codigo_uf:
            return "Informe codigo_municipio ou codigo_uf para localizar unidades de urgência."
        limit = min(max(limit, 1), _MAX_PAGINA)
        offset = max(offset, 0)
        lotes = await asyncio.gather(*(
            saude_client.buscar_estabelecimentos_por_tipo(
                codigo_tipo=codigo, codigo_municipio=codigo_municipio, codigo_uf=codigo_uf,
                status=1, limit=limit, offset=offset,
            )
            for codigo in TIPOS_URGENCIA
        ))
        unidades = [unidade for lote in lotes for unidade in lote]
        if not unidades:
            return ("O CNES não retornou unidades de urgência (tipos 42, 73, 76) para os filtros informados; "
                    f"isso não significa que não exista atendimento.\n{fonte(FONTE_CNES)}")
        linhas = [f"**Urgência no CNES** · {len(unidades)} unidade(s)"]
        linhas.extend(_linha(unidade, "urgência") for unidade in unidades[:limit])
        if len(unidades) > limit or any(len(lote) == limit for lote in lotes):
            linhas.append(rodape(min(len(unidades), limit), None, f"offset={offset + limit}"))
        linhas.append(fonte(FONTE_CNES))
        return "\n".join(linhas)

    @server.tool(name="resumo_rede_municipal")
    async def resumo_rede_municipal(
        ctx: Context,
        codigo_municipio: Annotated[str, Field(description="Código IBGE (7 dígitos) ou CNES (6 dígitos) do município.")],
    ) -> str:
        """Conta estabelecimentos de saúde ativos do município por tipo (CNES), sem totais nacionais."""
        unidades, pagina = [], 0
        while pagina < _MAX_RESUMO_PAGINAS:
            lote = await saude_client.buscar_estabelecimentos(
                codigo_municipio=codigo_municipio, status=1, limit=100, offset=pagina * 100,
            )
            unidades.extend(lote)
            if len(lote) < 100:
                break
            pagina += 1
        if not unidades:
            return f"Nenhum estabelecimento ativo retornado pelo CNES para o município {codigo_municipio}.\n{fonte(FONTE_CNES)}"
        tipos: dict[str, int] = {}
        for unidade in unidades:
            tipo = unidade.descricao_tipo or "Tipo não informado"
            tipos[tipo] = tipos.get(tipo, 0) + 1
        parcial = pagina >= _MAX_RESUMO_PAGINAS
        linhas = [
            f"**Rede de saúde — município {unidades[0].codigo_municipio or codigo_municipio}**",
            f"Estabelecimentos ativos: {len(unidades)}" + (" (contagem parcial: limite de leitura atingido)" if parcial else ""),
        ]
        linhas.extend(f"• {tipo}: {quantidade}" for tipo, quantidade in sorted(tipos.items(), key=lambda kv: (-kv[1], kv[0])))
        linhas.extend(["Leitos e profissionais não são consolidados por município nesta fonte.", fonte(FONTE_CNES)])
        return "\n".join(linhas)
