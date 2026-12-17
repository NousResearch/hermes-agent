"""Leitura dos eventos do `hermes chat --format stream-json` (ADR 0008).

As checagens dos roteiros olham chamadas de tool e o registro final, nunca o texto.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

TIPO_TOOL_USE = "tool_use"
TIPO_TOOL_RESULT = "tool_result"
TIPO_RESULT = "result"
# O prefixo que o Hermes põe no nome das tools MCP não é fixado aqui (ADR 0002):
# a tool é reconhecida pelo final do nome, depois de um destes separadores.
SEPARADORES_DE_PREFIXO = ("__", "_")


class SaidaInvalida(ValueError):
    pass


@dataclass(frozen=True)
class Evento:
    tipo: str
    dados: dict[str, Any]


@dataclass(frozen=True)
class Turno:
    fala: str
    eventos: tuple[Evento, ...]
    codigo_de_saida: int

    @property
    def resultado(self) -> Evento:
        finais = [e for e in self.eventos if e.tipo == TIPO_RESULT]
        if len(finais) != 1:
            raise SaidaInvalida(f"esperado um registro 'result' no turno, vieram {len(finais)}")
        return finais[0]

    @property
    def session_id(self) -> str:
        return str(self.resultado.dados.get("session_id") or "")


def ler_eventos(saida: str) -> tuple[Evento, ...]:
    eventos = []
    for numero, linha in enumerate(saida.splitlines(), start=1):
        if not linha.strip():
            continue
        try:
            dados = json.loads(linha)
        except json.JSONDecodeError as erro:
            raise SaidaInvalida(f"linha {numero} não é JSON: {linha[:120]!r}") from erro
        if not isinstance(dados, dict) or "type" not in dados:
            raise SaidaInvalida(f"linha {numero} não é um evento: {linha[:120]!r}")
        eventos.append(Evento(str(dados["type"]), dados))
    return tuple(eventos)


def e_a_tool(nome_no_evento: str, tool: str) -> bool:
    if nome_no_evento == tool:
        return True
    return any(nome_no_evento.endswith(sep + tool) for sep in SEPARADORES_DE_PREFIXO)


def chamadas(eventos: tuple[Evento, ...], tool: str) -> tuple[Evento, ...]:
    return tuple(e for e in eventos if e.tipo == TIPO_TOOL_USE and e_a_tool(str(e.dados.get("name", "")), tool))


def resultados(eventos: tuple[Evento, ...], tool: str) -> tuple[Evento, ...]:
    return tuple(e for e in eventos if e.tipo == TIPO_TOOL_RESULT and e_a_tool(str(e.dados.get("name", "")), tool))


def nomes_de_tools_chamadas(eventos: tuple[Evento, ...]) -> tuple[str, ...]:
    return tuple(str(e.dados.get("name", "")) for e in eventos if e.tipo == TIPO_TOOL_USE)
