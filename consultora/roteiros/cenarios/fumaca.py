"""Cenário `fumaca` (fatia 0): a conversa sobe, continua e o agente consulta o estado.

Prova o encanamento, não o comportamento: Hermes configurado, servidor MCP
alcançável, `--resume` mantendo a sessão e estado isolado por execução.
"""

from __future__ import annotations

from pathlib import Path

from cardapio.estado import Estado, carregar
from roteiros.cenario import Cenario, Checagem, falas_fixas
from roteiros.eventos import Turno, chamadas, resultados

TOOL_ESTADO = "consultar_estado"
FALAS = (
    "Oi! O que você já sabe sobre a minha cozinha?",
    "E o forno, você já sabe se eu tenho?",
)


def conferir(turnos: tuple[Turno, ...], caminho_estado: Path) -> tuple[Checagem, ...]:
    eventos = tuple(e for t in turnos for e in t.eventos)
    sessoes = {t.session_id for t in turnos}
    erros_da_tool = [r for r in resultados(eventos, TOOL_ESTADO) if r.dados.get("is_error")]
    carga = carregar(caminho_estado)
    return (
        Checagem(
            "todos os turnos terminaram sem erro",
            len(turnos) == len(FALAS) and all(t.codigo_de_saida == 0 for t in turnos),
            f"códigos de saída: {[t.codigo_de_saida for t in turnos]}",
        ),
        Checagem(
            "o segundo turno continuou a mesma sessão",
            len(sessoes) == 1 and "" not in sessoes,
            f"sessões: {sorted(sessoes)}",
        ),
        Checagem(
            "o estado foi consultado no primeiro turno",
            bool(turnos) and len(chamadas(turnos[0].eventos, TOOL_ESTADO)) >= 1,
            f"chamadas no total: {len(chamadas(eventos, TOOL_ESTADO))}",
        ),
        Checagem(
            "a tool de estado não devolveu erro",
            not erros_da_tool,
            f"erros: {len(erros_da_tool)}",
        ),
        # A despensa pode ter sido lida: a skill `conferir-despensa` lê a planilha
        # quando ela está nula. As duas falas são perguntas, então nada de cozinha entra.
        Checagem(
            "o estado final é legível e a cozinha continua sem resposta",
            carga.estado.model_copy(update={"despensa": None}) == Estado() and carga.aviso is None,
            carga.aviso or "",
        ),
    )


CENARIO = Cenario(
    nome="fumaca",
    limite_de_turnos=len(FALAS),
    proxima_fala=falas_fixas(FALAS),
    conferir=conferir,
)
