"""Formato de um cenário de roteiro e do resultado de uma execução (ADR 0008)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from roteiros.eventos import Turno


@dataclass(frozen=True)
class Checagem:
    nome: str
    passou: bool
    detalhe: str = ""


@dataclass(frozen=True)
class Cenario:
    nome: str
    limite_de_turnos: int
    # Devolve a próxima fala da Dona Maria, ou None quando o cenário chegou ao fim.
    proxima_fala: Callable[[tuple[Turno, ...]], str | None]
    # Confere a execução pelo estado final e pelas chamadas de tool, não pelo texto.
    conferir: Callable[[tuple[Turno, ...], Path], tuple[Checagem, ...]]
    # Posição (a primeira fala é 0) dos turnos que abrem uma sessão nova, sem o
    # histórico da anterior: é ela fechando a conversa e voltando outro dia (CA-23c).
    sessao_nova: frozenset[int] = field(default_factory=frozenset)


@dataclass(frozen=True)
class Execucao:
    cenario: str
    turnos: tuple[Turno, ...]
    checagens: tuple[Checagem, ...]
    pasta: Path

    @property
    def passou(self) -> bool:
        return bool(self.checagens) and all(c.passou for c in self.checagens)

    @property
    def tokens(self) -> int:
        return sum(int(t.resultado.dados.get("tokens", {}).get("total", 0)) for t in self.turnos)

    @property
    def duracao_ms(self) -> int:
        return sum(int(t.resultado.dados.get("duration_ms", 0)) for t in self.turnos)


def falas_fixas(falas: tuple[str, ...]) -> Callable[[tuple[Turno, ...]], str | None]:
    def proxima(turnos: tuple[Turno, ...]) -> str | None:
        return falas[len(turnos)] if len(turnos) < len(falas) else None

    return proxima
