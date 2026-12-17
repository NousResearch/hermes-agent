"""Servidor MCP `cardapio`: camada fina sobre o núcleo (ADR 0002).

Valida a entrada, chama o núcleo e devolve JSON. Nenhuma regra de negócio mora aqui.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from cardapio.estado import carregar

NOME_SERVIDOR = "cardapio"
VAR_ESTADO = "ESTADO_PATH"
# O Hermes repassa `${VAR}` literal quando a variável não está definida (ADR 0002).
MARCADOR_NAO_RESOLVIDO = "${"


class ConfiguracaoInvalida(RuntimeError):
    pass


def caminho_do_estado(ambiente: dict[str, str]) -> Path:
    valor = ambiente.get(VAR_ESTADO, "").strip()
    if not valor or valor.startswith(MARCADOR_NAO_RESOLVIDO):
        raise ConfiguracaoInvalida(
            f"A variável {VAR_ESTADO} não está definida. Preencha-a no .env do HERMES_HOME "
            "com o caminho absoluto do arquivo de estado."
        )
    caminho = Path(valor)
    if not caminho.is_absolute():
        raise ConfiguracaoInvalida(f"{VAR_ESTADO} precisa ser um caminho absoluto; veio '{valor}'.")
    return caminho


def criar_servidor(caminho_estado: Path) -> MCPServer:
    servidor = MCPServer(
        NOME_SERVIDOR,
        instructions="Contas e estado da consultora de cardápio da Dona Maria.",
    )

    @servidor.tool()
    def consultar_estado() -> dict[str, Any]:
        """Devolve tudo o que já está registrado: cozinha, despensa, pratos e orçamento.

        Use no começo de cada conversa, para retomar de onde parou, e sempre que
        ela perguntar o que você já sabe. Item da cozinha que não aparece em
        `estado.cozinha` ainda não foi respondido: não trate como "tem".
        Se `aviso` vier preenchido, conte a ela o que aconteceu.
        """
        carga = carregar(caminho_estado)
        return {"estado": carga.estado.model_dump(mode="json"), "aviso": carga.aviso}

    return servidor


def main() -> None:
    ambiente = dict(os.environ)
    criar_servidor(caminho_do_estado(ambiente)).run("stdio")


if __name__ == "__main__":
    main()
