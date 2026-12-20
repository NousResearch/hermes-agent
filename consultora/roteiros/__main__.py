"""Roda cenários de roteiro: python -m roteiros <cenário> [--repeticoes N]."""

from __future__ import annotations

import argparse
import os
import sys

import hermes_local
from roteiros.cenario import Cenario, Execucao
from roteiros.cenarios import despensa, fumaca, retomada
from roteiros.executor import executar

CENARIOS: dict[str, Cenario] = {c.nome: c for c in (fumaca.CENARIO, despensa.CENARIO, retomada.CENARIO)}


def _relatar(execucao: Execucao) -> None:
    situacao = "PASSOU" if execucao.passou else "FALHOU"
    print(f"\n[{situacao}] {execucao.cenario}: {len(execucao.turnos)} turno(s), "
          f"{execucao.tokens} tokens, {execucao.duracao_ms / 1000:.1f} s")
    for checagem in execucao.checagens:
        marca = "ok  " if checagem.passou else "FALHA"
        print(f"  {marca} {checagem.nome}" + (f" ({checagem.detalhe})" if checagem.detalhe else ""))
    print(f"  eventos em {execucao.pasta}")


def main() -> int:
    analisador = argparse.ArgumentParser(prog="roteiros", description=__doc__)
    analisador.add_argument("cenario", choices=sorted(CENARIOS))
    analisador.add_argument("--repeticoes", type=int, default=1)
    argumentos = analisador.parse_args()
    if argumentos.repeticoes < 1:
        analisador.error("--repeticoes precisa ser pelo menos 1")
    try:
        execucoes = [executar(CENARIOS[argumentos.cenario], dict(os.environ)) for _ in range(argumentos.repeticoes)]
    except hermes_local.AmbienteIncompleto as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 1
    for execucao in execucoes:
        _relatar(execucao)
    aprovadas = sum(e.passou for e in execucoes)
    print(f"\n{aprovadas}/{len(execucoes)} execuções passaram.")
    return 0 if aprovadas == len(execucoes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
