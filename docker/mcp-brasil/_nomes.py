"""Nomes curtos para ferramentas cujo nome no Hermes passaria de 64 caracteres.

O Hermes publica cada ferramenta como `mcp__mcp_brasil__<nome>` (17 caracteres
de prefixo). Provedores de modelo aceitam no máximo 64; acima disso o cliente
encurta o nome com um sufixo hash, e o modelo não acha mais a ferramenta pelo
nome que aparece na documentação. Aqui a ferramenta upstream é renomeada dentro
da própria feature, mantendo descrição, schema e implementação.

Ordem: depois dos módulos de domínio e antes do `_guard`, para que as políticas
transversais vejam o nome final.
"""

from __future__ import annotations

import asyncio
import logging

from _compat import OVERRIDDEN, feature_server, mounted_server

log = logging.getLogger("mcp_brasil.hermes")

LIMITE_HERMES = 64
PREFIXO_HERMES = "mcp__mcp_brasil__"

# (feature, subfeature ou None, nome atual na feature, nome novo na feature)
RENOMEAR: tuple[tuple[str, str | None, str, str], ...] = (
    ("compras", "contratosgovbr", "consultar_empenhos_contrato", "empenhos_contrato"),
    ("compras", "contratosgovbr", "consultar_faturas_contrato", "faturas_contrato"),
    ("compras", "contratosgovbr", "consultar_historico_contrato", "historico_contrato"),
    ("compras", "contratosgovbr", "consultar_terceirizados_contrato", "terceirizados_contrato"),
    ("transparencia", None, "consultar_coronavirus_transferencias", "coronavirus_transferencias"),
    ("transparencia", None, "buscar_empresas_beneficios_fiscais", "empresas_beneficios_fiscais"),
    ("anac_pontualidade", None, "pontualidade_aeroporto_partida", "aeroporto_partida"),
    ("anuncios_eleitorais", None, "buscar_anuncios_por_financiador", "anuncios_por_financiador"),
    ("anuncios_eleitorais", None, "analisar_demografia_anuncios", "demografia_anuncios"),
)


def _obter(provider, nome: str):
    tool = provider._components.get(f"tool:{nome}@")  # noqa: SLF001 - caminho rápido, sem loop
    if tool is not None:
        return tool
    try:
        return asyncio.run(provider.get_tool(nome))
    except RuntimeError:  # já dentro de um loop: sem como resolver aqui
        return None


def _servidor(feature: str, sub: str | None):
    server = feature_server(feature)
    if server is None or sub is None:
        return server
    return mounted_server(server, sub)


def install(mcp) -> None:  # noqa: ARG001 - mesma assinatura dos outros módulos
    for feature, sub, atual, novo in RENOMEAR:
        server = _servidor(feature, sub)
        if server is None:
            continue
        provider = server.local_provider
        tool = _obter(provider, atual)
        if tool is None:
            log.warning("Renomear: %s/%s não encontrada; nome mantido.", feature, atual)
            continue
        provider.remove_tool(atual)
        provider.add_tool(tool.model_copy(update={"name": novo}))
        publico = "_".join(p for p in (feature, sub, novo) if p)
        OVERRIDDEN.add(publico)
        log.info("Renomeada %s -> %s (%d caracteres no Hermes).", atual, publico, len(PREFIXO_HERMES + publico))
