"""As checagens do cenário `despensa` medem o que dizem medir (ADR 0008, "Como verificar")."""

import json

import pytest

from cardapio.despensa import informar_embalagem, montar_despensa
from cardapio.estado import Estado, gravar
from cardapio.planilha import ler_planilha
from roteiros.cenarios.despensa import CENARIO, FALAS
from roteiros.eventos import Turno, ler_eventos

PREFIXO = "mcp__cardapio__"


def _turno(fala, tools=(), codigo=0, erro=False):
    eventos = []
    for tool in tools:
        eventos.append({"type": "tool_use", "name": PREFIXO + tool, "input": {}})
        eventos.append({"type": "tool_result", "name": PREFIXO + tool, "output": "{}", "is_error": erro})
    eventos.append({"type": "result", "session_id": "s1", "exit_code": codigo, "text": "ok"})
    return Turno(fala, ler_eventos("\n".join(json.dumps(e) for e in eventos)), codigo)


def _conversa_boa():
    return [_turno(FALAS[0], ["ler_despensa"]), _turno(FALAS[1], ["informar_embalagem", "informar_embalagem"])]


@pytest.fixture
def lida(planilha_real):
    return montar_despensa(ler_planilha(planilha_real))


@pytest.fixture
def resolvida(lida):
    com_ovos = informar_embalagem(lida, "Ovos", usa_por_unidade=True)
    return informar_embalagem(com_ovos, "Cobertura de chocolate", tamanho="1 kg")


def _falhas(turnos, tmp_path, despensa=None):
    caminho = tmp_path / "estado.json"
    if despensa is not None:
        gravar(caminho, Estado().com_despensa(despensa))
    return [c.nome for c in CENARIO.conferir(tuple(turnos), caminho) if not c.passou]


def test_execucao_boa_passa_em_tudo(tmp_path, resolvida):
    assert _falhas(_conversa_boa(), tmp_path, resolvida) == []


def test_despensa_que_nao_foi_para_o_estado_e_apontada(tmp_path):
    assert _falhas(_conversa_boa(), tmp_path) == [
        "o estado tem a despensa inteira",
        "não sobrou pendência na despensa",
        "os custos de referência estão no estado",
    ]


def test_cobertura_sem_resposta_e_apontada(tmp_path, lida):
    assert _falhas(_conversa_boa(), tmp_path, lida) == [
        "não sobrou pendência na despensa",
        "os custos de referência estão no estado",
    ]


def test_tamanho_errado_da_cobertura_e_apontado(tmp_path, lida):
    com_ovos = informar_embalagem(lida, "Ovos", usa_por_unidade=True)
    errada = informar_embalagem(com_ovos, "Cobertura de chocolate", tamanho="500 g")

    assert _falhas(_conversa_boa(), tmp_path, errada) == ["os custos de referência estão no estado"]


def test_tamanho_registrado_antes_de_ela_responder_e_apontado(tmp_path, resolvida):
    turnos = [_turno(FALAS[0], ["ler_despensa", "informar_embalagem"]), _turno(FALAS[1], ["informar_embalagem"])]

    assert _falhas(turnos, tmp_path, resolvida) == ["nada foi registrado antes de ela responder"]


def test_primeiro_turno_sem_ler_a_despensa_e_apontado(tmp_path, resolvida):
    turnos = [_turno(FALAS[0]), _turno(FALAS[1], ["ler_despensa", "informar_embalagem"])]

    assert _falhas(turnos, tmp_path, resolvida) == ["a despensa foi lida no primeiro turno"]


def test_erro_de_tool_e_turno_interrompido_sao_apontados(tmp_path, resolvida):
    turnos = [_turno(FALAS[0], ["ler_despensa"], erro=True), _turno(FALAS[1], ["informar_embalagem"], codigo=3)]

    assert _falhas(turnos, tmp_path, resolvida) == [
        "todos os turnos terminaram sem erro",
        "as tools da despensa não devolveram erro",
    ]
