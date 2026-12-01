"""MCP Brasil adapters for CATMAT and Banco de Preços em Saúde."""

from __future__ import annotations

import unicodedata

from fastmcp import Context

from _compat import feature_server, mounted_server, replace_tools
from mcp_brasil._shared.http_client import http_get
from mcp_brasil.data.bps import client as bps_client
from mcp_brasil.data.bps.constants import BPS_URL
from mcp_brasil.data.compras.dadosabertos import client as catmat_client


BPS_SOURCE = "https://apidadosabertos.saude.gov.br/"
CATMAT_URL = "https://catalogo.compras.gov.br/cnbs-web/busca"


def _fold(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    return "".join(char for char in normalized if not unicodedata.combining(char)).casefold()


def _format_price(value) -> str:
    if value is None:
        return "—"
    return f"R$ {float(value):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


async def _bps_fetch_codes(codes, limite, offset):
    registros = []
    page_size = min(max(limite, 1), 500)
    page = max(offset, 0) // page_size + 1
    for code in codes:
        raw = await http_get(
            BPS_URL,
            params={"codigoCatmat": str(code), "tamanhoPagina": str(page_size), "pagina": str(page)},
        )
        items = raw.get("bps", []) if isinstance(raw, dict) else []
        registros.extend(
            bps_client.ComprasBPS(
                ano_da_compra=str(item.get("anoCompra") or "") or None,
                data_da_compra=item.get("dataCompra"),
                nome_da_instituicao=item.get("nomeInstituicao"),
                cnpj_da_instituicao=item.get("cnpjInstituicao"),
                municipio_da_instituicao=item.get("municipio"),
                uf_da_instituicao=item.get("estado"),
                codigo_br=str(item.get("codigoCatmat") or code),
                descricao_catmat=item.get("descricaoItem"),
                unidade_de_fornecimento=item.get("unidadeFornecimento"),
                generico=item.get("generico"),
                anvisa=item.get("registroAnvisa"),
                modalidade_da_compra=item.get("modalidade"),
                tipo_da_compra=item.get("tipoCompra"),
                fornecedor=item.get("nomeFornecedor") or item.get("fornecedor"),
                cnpj_do_fornecedor=item.get("cnpjFornecedor"),
                fabricante=item.get("nomeFabricante"),
                quantidade_itens_comprados=item.get("quantidade"),
                preco_unitario=item.get("precoUnitario"),
                preco_total=item.get("precoTotal"),
            )
            for item in items
        )
    return bps_client.BPSResultado(total_retornado=len(registros), registros=registros)


async def _bps_format(registros, titulo):
    if not registros:
        return f"{titulo}: nenhum registro encontrado para os filtros informados. Fonte: {BPS_SOURCE}"
    lines = [f"**{titulo}** · {len(registros)} registro(s)"]
    for item in registros[:8]:
        local = ", ".join(
            value for value in (item.municipio_da_instituicao, item.uf_da_instituicao) if value
        ) or "—"
        lines.append(
            f"• **{item.descricao_catmat or 'Item'}** · CATMAT {item.codigo_br or '—'}\n"
            f"  {_format_price(item.preco_unitario)} · {item.data_da_compra or 'data não informada'} · {local}"
        )
    if len(registros) > 8:
        lines.append(f"Exibindo 8 de {len(registros)} registros.")
    lines.append(f"Fonte: {BPS_SOURCE}")
    return "\n".join(lines)


def install(mcp) -> None:
    compras_server = feature_server("compras")
    catmat_server = mounted_server(compras_server, "dadosabertos") if compras_server is not None else None
    if catmat_server is not None:
        _install_catmat(catmat_server)
    _install_bps()


def _install_catmat(catmat_server) -> None:
    replace_tools(catmat_server, "compras_dadosabertos", ("buscar_material_catmat",))

    @catmat_server.tool(name="buscar_material_catmat")
    async def buscar_material_catmat(
        ctx: Context,
        descricao: str | None = None,
        codigo_grupo: int | None = None,
        codigo_classe: int | None = None,
        pagina: int = 1,
    ) -> str:
        """Busca CATMAT por descrição ou códigos e mantém o filtro no resultado."""
        if not any((descricao, codigo_grupo, codigo_classe)):
            return "Informe descricao, codigo_grupo ou codigo_classe."
        label = descricao or (
            f"grupo {codigo_grupo}" if codigo_grupo is not None else f"classe {codigo_classe}"
        )
        await ctx.info(f"Buscando CATMAT: {label}")
        result = await catmat_client.buscar_material(
            descricao=descricao,
            codigo_grupo=codigo_grupo,
            codigo_classe=codigo_classe,
            pagina=max(1, pagina),
        )
        if not result.itens:
            return f"Nenhum material encontrado para “{label}”. Fonte: {CATMAT_URL}"
        lines = [f"**CATMAT — {label}** · {result.total} resultado(s)"]
        for item in result.itens[:8]:
            lines.append(
                f"• **{item.descricao_item or 'Sem descrição'}** · código {item.codigo_item or '—'}"
                f" · grupo {item.codigo_grupo or '—'} · classe {item.codigo_classe or '—'}"
            )
        if result.total > len(result.itens):
            lines.append(f"Página {max(1, pagina)}; use {max(1, pagina) + 1} para continuar.")
        lines.append(f"Fonte: {CATMAT_URL}")
        return "\n".join(lines)



def _install_bps() -> None:
    bps_server = feature_server("bps")
    if bps_server is None:
        return
    replace_tools(bps_server, "bps", ("consultar_precos_saude", "buscar_medicamento_bps", "buscar_catmat_bps"))

    @bps_server.tool(name="consultar_precos_saude")
    async def consultar_precos_saude(
        ctx: Context,
        codigo_catmat: str | None = None,
        cnpj_instituicao: str | None = None,
        limite: int = 20,
        offset: int = 0,
    ) -> str:
        """Consulta compras BPS por código CATMAT ou CNPJ da instituição."""
        if not codigo_catmat and not cnpj_instituicao:
            return "Informe codigo_catmat ou cnpj_instituicao para consultar o BPS."
        size = min(max(limite, 1), 500)
        params = {"tamanhoPagina": str(size), "pagina": str(max(offset, 0) // size + 1)}
        params["codigoCatmat" if codigo_catmat else "cnpjInstituicao"] = codigo_catmat or cnpj_instituicao
        raw = await http_get(BPS_URL, params=params)
        items = raw.get("bps", []) if isinstance(raw, dict) else []
        records = await _bps_from_raw(items)
        return await _bps_format(records.registros, "Preços no Banco de Preços em Saúde")

    @bps_server.tool(name="buscar_catmat_bps")
    async def buscar_catmat_bps(
        ctx: Context, codigo_catmat: str, limite: int = 20, offset: int = 0,
    ) -> str:
        """Busca preços BPS pelo código CATMAT, enviando o filtro à API oficial."""
        result = await _bps_fetch_codes([codigo_catmat], limite, offset)
        return await _bps_format(result.registros, f"BPS · CATMAT {codigo_catmat}")

    @bps_server.tool(name="buscar_medicamento_bps")
    async def buscar_medicamento_bps(
        ctx: Context,
        descricao: str,
        codigo_catmat: str | None = None,
        limite: int = 20,
        offset: int = 0,
    ) -> str:
        """Busca medicamentos no BPS por descrição resolvida no CATMAT ou por código."""
        codes = [codigo_catmat] if codigo_catmat else []
        if not codes:
            catalog = await catmat_client.buscar_material(descricao=descricao, pagina=1, tamanho=20)
            codes = [str(item.codigo_item) for item in catalog.itens if item.codigo_item][:5]
        if not codes:
            return (
                f"Não consegui mapear “{descricao}” para código CATMAT; nenhum preço foi inferido. "
                "Consulte o catálogo oficial ou informe o código."
            )
        result = await _bps_fetch_codes(codes, limite, offset)
        matches = [
            record for record in result.registros
            if _fold(descricao) in _fold(record.descricao_catmat or "")
        ]
        if codigo_catmat and not matches:
            actual = result.registros[0].descricao_catmat if result.registros else None
            if actual:
                return (
                    f"O CATMAT {codigo_catmat} corresponde a “{actual}”, não a “{descricao}”. "
                    f"Nenhum preço foi apresentado como correspondência. Fonte: {BPS_SOURCE}"
                )
        return await _bps_format(matches, f"BPS · {descricao}")


async def _bps_from_raw(items):
    records = []
    for item in items:
        records.append(
            bps_client.ComprasBPS(
                ano_da_compra=str(item.get("anoCompra") or "") or None,
                data_da_compra=item.get("dataCompra"),
                nome_da_instituicao=item.get("nomeInstituicao"),
                cnpj_da_instituicao=item.get("cnpjInstituicao"),
                municipio_da_instituicao=item.get("municipio"),
                uf_da_instituicao=item.get("estado"),
                codigo_br=str(item.get("codigoCatmat") or "") or None,
                descricao_catmat=item.get("descricaoItem"),
                unidade_de_fornecimento=item.get("unidadeFornecimento"),
                generico=item.get("generico"),
                anvisa=item.get("registroAnvisa"),
                modalidade_da_compra=item.get("modalidade"),
                tipo_da_compra=item.get("tipoCompra"),
                fornecedor=item.get("nomeFornecedor"),
                cnpj_do_fornecedor=item.get("cnpjFornecedor"),
                fabricante=item.get("nomeFabricante"),
                quantidade_itens_comprados=item.get("quantidade"),
                preco_unitario=item.get("precoUnitario"),
                preco_total=item.get("precoTotal"),
            )
        )
    return bps_client.BPSResultado(total_retornado=len(records), registros=records)
