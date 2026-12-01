"""Preparo de bases grandes fora do caminho da chamada.

Downloads de dezenas de MB (S2ID, candidaturas TSE, ANVISA) não cabem no
orçamento de tempo de uma ferramenta. `preparar` inicia o preparo uma única
vez em segundo plano, espera alguns segundos e, se ainda não terminou, avisa
o modelo para tentar de novo em vez de bloquear até o timeout do cliente.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

log = logging.getLogger("mcp_brasil.hermes")

_tasks: dict[str, asyncio.Task] = {}


def _log_falha(task: asyncio.Task, nome: str) -> None:
    if not task.cancelled() and task.exception() is not None:
        log.warning("Preparo da base %s falhou: %s", nome, task.exception())


class BasePreparando(Exception):
    """A base ainda está sendo baixada; a chamada deve ser repetida depois."""

    def __init__(self, nome: str):
        super().__init__(nome)
        self.nome = nome


async def preparar(chave: str, nome: str, funcao: Callable[[], object], espera: float = 20.0):
    """Executa `funcao` (síncrona) em thread, compartilhada entre chamadas.

    Retorna o resultado se terminar em `espera` segundos. Caso contrário,
    levanta BasePreparando e deixa o preparo seguir em segundo plano.
    Falhas do preparo são propagadas para a chamada seguinte, que tenta de novo.
    """
    task = _tasks.get(chave)
    if task is None or task.done():
        # A função verifica o próprio cache; rodar de novo é barato quando a
        # base já está pronta e garante que TTLs sejam respeitados.
        task = asyncio.get_running_loop().create_task(asyncio.to_thread(funcao))
        task.add_done_callback(lambda t, nome=nome: _log_falha(t, nome))
        _tasks[chave] = task
    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout=espera)
    except TimeoutError:
        log.info("Base %s ainda em preparo em segundo plano.", nome)
        raise BasePreparando(nome) from None
