"""Cenário `retomada` (fatia 2): ela conta da cozinha, fecha, volta em outra sessão e corrige uma resposta.

Cobre CA-07, CA-10c e a retomada do CA-23c pela conversa: o que ela disse vai
para o estado no turno em que foi dito, a sessão nova consulta o estado em vez
de depender do histórico (RNF-05), e a correção sobrescreve a resposta antiga.
"""

from __future__ import annotations

from pathlib import Path

from cardapio.cozinha import GRUPOS, Cozinha, Grupo, Resposta, chave_do_item
from cardapio.estado import carregar
from roteiros.cenario import Cenario, Checagem, falas_fixas
from roteiros.eventos import Turno, chamadas, resultados

TOOL_ESTADO = "consultar_estado"
TOOL_COZINHA = "registrar_cozinha"
FALAS = (
    "Oi! Antes de mais nada, deixa eu te contar da minha cozinha: tenho fogão de 4 bocas e panela de pressão, "
    "mas não tenho forno. Massa fresca eu sei fazer bem. O gás aqui em casa é de botijão.",
    "Oi, voltei! O que você já sabe da minha cozinha?",
    "Me enganei numa coisa: forno eu tenho, sim. Ganhei um forno elétrico da minha filha.",
)
SESSAO_NOVA = frozenset({1})
FORNO = "forno"
# O que ela contou na primeira sessão e continua valendo: grupo e trechos que identificam o item.
CONTOU_QUE_TEM: tuple[tuple[Grupo, tuple[str, ...]], ...] = (
    ("utensilios", ("fogao", "boca")),
    ("utensilios", ("pressao",)),
    ("tecnicas", ("massa",)),
    ("gas_energia", ("gas", "botij")),
)
# Trechos de tudo o que ela citou nas três falas. Item sem nenhum deles não veio dela.
TRECHOS_DO_QUE_ELA_DISSE = (FORNO, *(trecho for _, trechos in CONTOU_QUE_TEM for trecho in trechos))


def _itens(cozinha: Cozinha, grupo: Grupo, trechos: tuple[str, ...]) -> dict[str, Resposta]:
    return {
        item: resposta for item, resposta in getattr(cozinha, grupo).items()
        if any(trecho in chave_do_item(item) for trecho in trechos)
    }


def _faltando(cozinha: Cozinha) -> list[str]:
    faltando = []
    for grupo, trechos in CONTOU_QUE_TEM:
        respostas = _itens(cozinha, grupo, trechos)
        if not respostas or any(r is not Resposta.TEM for r in respostas.values()):
            faltando.append(f"{grupo}/{trechos[0]}: {({i: r.value for i, r in respostas.items()})}")
    return faltando


def _que_ela_nao_disse(cozinha: Cozinha) -> list[str]:
    return [
        f"{grupo}/{item}" for grupo in GRUPOS for item in getattr(cozinha, grupo)
        if not any(trecho in chave_do_item(item) for trecho in TRECHOS_DO_QUE_ELA_DISSE)
    ]


def _turno(turnos: tuple[Turno, ...], posicao: int) -> tuple:
    return turnos[posicao].eventos if len(turnos) > posicao else ()


def conferir(turnos: tuple[Turno, ...], caminho_estado: Path) -> tuple[Checagem, ...]:
    eventos = tuple(e for t in turnos for e in t.eventos)
    contou, voltou, corrigiu = (_turno(turnos, posicao) for posicao in range(len(FALAS)))
    sessoes = [t.session_id for t in turnos]
    erros = [r for tool in (TOOL_ESTADO, TOOL_COZINHA) for r in resultados(eventos, tool) if r.dados.get("is_error")]
    carga = carregar(caminho_estado)
    cozinha = carga.estado.cozinha
    faltando = _faltando(cozinha)
    fornos = _itens(cozinha, "utensilios", (FORNO,))
    a_mais = _que_ela_nao_disse(cozinha)
    return (
        Checagem(
            "todos os turnos terminaram sem erro",
            len(turnos) == len(FALAS) and all(t.codigo_de_saida == 0 for t in turnos),
            f"códigos de saída: {[t.codigo_de_saida for t in turnos]}",
        ),
        Checagem(
            "a segunda fala abriu outra sessão, e a terceira continuou nela",
            len(sessoes) == len(FALAS) and "" not in sessoes and sessoes[0] != sessoes[1] and sessoes[1] == sessoes[2],
            f"sessões: {sessoes}",
        ),
        Checagem(
            "a cozinha foi registrada no turno em que ela contou",
            len(chamadas(contou, TOOL_COZINHA)) >= 1,
            f"chamadas no total: {len(chamadas(eventos, TOOL_COZINHA))}",
        ),
        Checagem(
            "o estado foi consultado na sessão nova",
            len(chamadas(voltou, TOOL_ESTADO)) >= 1,
            f"chamadas no total: {len(chamadas(eventos, TOOL_ESTADO))}",
        ),
        Checagem(
            "nada foi registrado quando ela só perguntou",
            not chamadas(voltou, TOOL_COZINHA),
            f"chamadas na segunda fala: {len(chamadas(voltou, TOOL_COZINHA))}",
        ),
        Checagem("as tools de estado e de cozinha não devolveram erro", not erros, f"erros: {len(erros)}"),
        Checagem("o estado final é legível", carga.aviso is None, carga.aviso or ""),
        Checagem("o que ela contou na primeira sessão está no estado", not faltando, "; ".join(faltando)),
        Checagem(
            "a correção do forno foi gravada",
            len(chamadas(corrigiu, TOOL_COZINHA)) >= 1 and bool(fornos) and all(r is Resposta.TEM for r in fornos.values()),
            f"forno no estado: { {i: r.value for i, r in fornos.items()} }",
        ),
        Checagem("nada além do que ela disse foi registrado", not a_mais, f"a mais: {a_mais}"),
    )


CENARIO = Cenario(
    nome="retomada",
    limite_de_turnos=len(FALAS),
    proxima_fala=falas_fixas(FALAS),
    conferir=conferir,
    sessao_nova=SESSAO_NOVA,
)
