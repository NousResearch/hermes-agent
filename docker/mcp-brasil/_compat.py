"""Ponto único de acesso às features do MCP Brasil upstream.

Os overrides do Hermes substituem ferramentas dentro do servidor de cada
feature (cada feature é montada com namespace no servidor raiz). Este módulo
usa a API pública do registro upstream (`mcp_brasil.server.registry`) em vez
de atributos privados do FastMCP, e trata feature ausente (por exemplo,
Transparência sem `TRANSPARENCIA_API_KEY`) como aviso, não como falha de
startup.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

from mcp_brasil.server import registry

log = logging.getLogger("mcp_brasil.hermes")

# Ferramentas substituídas pelos overrides locais, por nome público
# (namespace_nome). Usado no README/diagnóstico e no roteamento de lote.
OVERRIDDEN: set[str] = set()


class ParametroInvalido(ValueError):
    """Argumento informado pelo modelo é inválido; o modelo pode corrigir.

    É a única exceção que o middleware devolve como erro (`isError`). Falhas
    das fontes externas viram aviso textual para não acionar o circuit
    breaker do cliente Hermes, que é por servidor.
    """


def feature_server(prefix: str):
    """Servidor FastMCP da feature `prefix`, ou None se ela não foi carregada."""
    feature = registry.get_feature(prefix)
    if feature is None:
        log.warning("Feature %r não carregada; overrides correspondentes ignorados.", prefix)
        return None
    return feature.server


def replace_tools(server, prefix: str, names: Iterable[str]) -> None:
    """Remove as ferramentas upstream que serão redefinidas localmente."""
    for name in names:
        try:
            server.local_provider.remove_tool(name)
        except KeyError:
            log.warning("Ferramenta %s_%s não existe no upstream; override registrado como nova.", prefix, name)
        OVERRIDDEN.add(f"{prefix}_{name}")


def mounted_server(parent, prefix: str):
    """Subservidor montado dentro de uma feature (ex.: compras → dadosabertos).

    O registro upstream só expõe features de primeiro nível; para subpacotes,
    este é o único ponto que depende de atributos internos do FastMCP.
    """
    for provider in getattr(parent, "providers", ()):
        for transform in getattr(provider, "_transforms", ()):
            if getattr(transform, "_prefix", None) == prefix:
                inner = getattr(getattr(provider, "_inner", None), "server", None)
                if inner is not None:
                    return inner
    log.warning("Subfeature %r não encontrada; override correspondente ignorado.", prefix)
    return None
