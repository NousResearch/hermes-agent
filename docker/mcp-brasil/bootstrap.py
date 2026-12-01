"""Inicializa o MCP Brasil upstream com os overrides do Hermes.

Este diretório é montado no container (docker-compose: ./docker/mcp-brasil →
/app/hermes) e este arquivo é o entrypoint. Cada módulo de domínio expõe
`install(mcp)`; a ordem abaixo importa:

1. `endpoints`: corrige rotas e contratos de clientes upstream (sem tools);
2. domínios e adapters: substituem ferramentas dentro de cada feature;
3. `_nomes`: encurta nomes que passariam de 64 caracteres no Hermes;
4. `_guard`: políticas transversais (tempo limite, erros, corte de resposta,
   anotações, descrições de parâmetros e roteamento do `executar_lote`).

Veja README.md nesta pasta para a lista de overrides e como atualizar o pin.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True  # diretório montado como somente leitura

from mcp_brasil.server import mcp  # noqa: E402

import _guard  # noqa: E402
import _nomes  # noqa: E402
import anp_precos  # noqa: E402
import anvisa  # noqa: E402
import b3  # noqa: E402
import compras_bps  # noqa: E402
import defesa_civil  # noqa: E402
import endpoints  # noqa: E402
import farmacia_popular  # noqa: E402
import ibge  # noqa: E402
import inpe  # noqa: E402
import jurisprudencia  # noqa: E402
import legislativo  # noqa: E402
import pf_prf  # noqa: E402
import pix  # noqa: E402
import saude  # noqa: E402
import transparencia  # noqa: E402
import tse  # noqa: E402
import tse_votacao  # noqa: E402
from _compat import OVERRIDDEN  # noqa: E402

log = logging.getLogger("mcp_brasil.hermes")

MODULES = (
    endpoints,
    saude, farmacia_popular, b3, ibge, legislativo, pix, tse,
    transparencia, anp_precos, compras_bps, tse_votacao, jurisprudencia,
    anvisa, inpe, pf_prf, defesa_civil,
)


def install_all(server=mcp) -> None:
    for module in MODULES:
        module.install(server)
    _nomes.install(server)
    _guard.install(server)
    log.info("Overrides Hermes instalados: %d ferramentas substituídas.", len(OVERRIDDEN))


if __name__ == "__main__":
    logging.basicConfig(level=os.environ.get("MCP_BRASIL_HERMES_LOG_LEVEL", "INFO"))
    install_all()
    run_kwargs = {"transport": "streamable-http", "host": "0.0.0.0",
                  "port": int(os.environ.get("MCP_BRASIL_PORT", "8061"))}
    # Sem sessão no servidor: todas as ferramentas são de leitura, e uma sessão
    # perdida (reinício, ociosidade) derrubava o cliente Hermes com
    # "Session not found". MCP_BRASIL_STATELESS=0 volta ao modo com sessão.
    if os.environ.get("MCP_BRASIL_STATELESS", "1").strip().lower() not in ("0", "false", "no"):
        run_kwargs["stateless_http"] = True
    mcp.run(**run_kwargs)
