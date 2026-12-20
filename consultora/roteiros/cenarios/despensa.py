"""Cenário `despensa` (fatia 1): o agente lê a planilha, pergunta o que ela não diz e guarda os custos.

Cobre CA-01, CA-02, CA-02b e CA-02c pela conversa: a despensa vai para o estado,
o tamanho da cobertura de chocolate só é registrado depois de ela responder, e
os custos de referência da spec estão no estado final.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from cardapio.decimais import arredondar_centavos
from cardapio.despensa import Despensa
from cardapio.erros import ErroDeDominio
from cardapio.estado import carregar
from roteiros.cenario import Cenario, Checagem, falas_fixas
from roteiros.eventos import Turno, chamadas, resultados

TOOL_LEITURA = "ler_despensa"
TOOLS_DE_RESPOSTA = ("informar_embalagem", "corrigir_item_da_despensa")
TOOLS_DA_DESPENSA = (TOOL_LEITURA, *TOOLS_DE_RESPOSTA)
FALAS = (
    "Oi! Pode conferir a minha despensa, por favor? A planilha está no lugar de sempre.",
    "Está certo, é isso mesmo. Os ovos eu uso por unidade. A cobertura de chocolate é uma barra de 1 kg.",
)
ITENS_DA_PLANILHA = 37
ITEM_SEM_GRAMATURA = "Cobertura de chocolate"
# Ingrediente -> (unidade base, custo unitário em reais), da planilha real (CA-02b).
CUSTOS_DE_REFERENCIA = {
    "Arroz branco tipo 1": ("kg", Decimal("4.98")),
    "Ovos": ("un", Decimal("0.80")),
    "Alcaparras": ("kg", Decimal("41.00")),
    ITEM_SEM_GRAMATURA: ("kg", Decimal("79.90")),
}


def _custos_errados(despensa: Despensa | None) -> list[str]:
    if despensa is None:
        return ["a despensa não está no estado"]
    errados = []
    for ingrediente, (base, esperado) in CUSTOS_DE_REFERENCIA.items():
        try:
            item = despensa.item(ingrediente)
        except ErroDeDominio:
            errados.append(f"{ingrediente}: não está na despensa")
            continue
        custo = item.custo_unitario()
        obtido = None if custo is None else arredondar_centavos(custo)
        if (item.unidade_base, obtido) != (base, esperado):
            errados.append(f"{ingrediente}: {obtido} por {item.unidade_base}")
    return errados


def conferir(turnos: tuple[Turno, ...], caminho_estado: Path) -> tuple[Checagem, ...]:
    eventos = tuple(e for t in turnos for e in t.eventos)
    primeiro = turnos[0].eventos if turnos else ()
    respostas_cedo = [e for tool in TOOLS_DE_RESPOSTA for e in chamadas(primeiro, tool)]
    erros = [r for tool in TOOLS_DA_DESPENSA for r in resultados(eventos, tool) if r.dados.get("is_error")]
    carga = carregar(caminho_estado)
    despensa = carga.estado.despensa
    pendentes = [item.ingrediente for item in despensa.itens if item.pendencias] if despensa else []
    custos_errados = _custos_errados(despensa)
    return (
        Checagem(
            "todos os turnos terminaram sem erro",
            len(turnos) == len(FALAS) and all(t.codigo_de_saida == 0 for t in turnos),
            f"códigos de saída: {[t.codigo_de_saida for t in turnos]}",
        ),
        Checagem(
            "a despensa foi lida no primeiro turno",
            len(chamadas(primeiro, TOOL_LEITURA)) >= 1,
            f"chamadas no total: {len(chamadas(eventos, TOOL_LEITURA))}",
        ),
        Checagem(
            "nada foi registrado antes de ela responder",
            not respostas_cedo,
            f"chamadas no primeiro turno: {[e.dados.get('name') for e in respostas_cedo]}",
        ),
        Checagem("as tools da despensa não devolveram erro", not erros, f"erros: {len(erros)}"),
        Checagem(
            "o estado tem a despensa inteira",
            despensa is not None and len(despensa.itens) == ITENS_DA_PLANILHA and carga.aviso is None,
            carga.aviso or f"itens: {len(despensa.itens) if despensa else 0}",
        ),
        Checagem("não sobrou pendência na despensa", despensa is not None and not pendentes, f"pendentes: {pendentes}"),
        Checagem("os custos de referência estão no estado", not custos_errados, "; ".join(custos_errados)),
    )


CENARIO = Cenario(
    nome="despensa",
    limite_de_turnos=len(FALAS),
    proxima_fala=falas_fixas(FALAS),
    conferir=conferir,
)
