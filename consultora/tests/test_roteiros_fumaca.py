"""As checagens do cenário `fumaca` medem o que dizem medir (ADR 0008, "Como verificar")."""

import json

from cardapio.despensa import montar_despensa
from cardapio.cozinha import Resposta
from cardapio.estado import Estado, gravar
from cardapio.planilha import ler_planilha
from roteiros.cenarios.fumaca import CENARIO, FALAS
from roteiros.eventos import Turno, ler_eventos


def _turno(fala, session_id="s1", codigo=0, chamou=True, erro=False):
    eventos = [{"type": "system", "subtype": "init", "session_id": ""}]
    if chamou:
        eventos.append({"type": "tool_use", "name": "mcp__cardapio__consultar_estado", "input": {}})
        eventos.append({"type": "tool_result", "name": "mcp__cardapio__consultar_estado", "output": "{}", "is_error": erro})
    eventos.append({"type": "result", "session_id": session_id, "exit_code": codigo, "text": "ok"})
    return Turno(fala, ler_eventos("\n".join(json.dumps(e) for e in eventos)), codigo)


def _falhas(turnos, caminho):
    return [c.nome for c in CENARIO.conferir(tuple(turnos), caminho) if not c.passou]


def test_execucao_boa_passa_em_tudo(tmp_path):
    turnos = [_turno(FALAS[0]), _turno(FALAS[1], chamou=False)]

    assert _falhas(turnos, tmp_path / "estado.json") == []


def test_sessao_que_nao_continuou_e_apontada(tmp_path):
    turnos = [_turno(FALAS[0], session_id="s1"), _turno(FALAS[1], session_id="s2")]

    assert _falhas(turnos, tmp_path / "estado.json") == ["o segundo turno continuou a mesma sessão"]


def test_primeiro_turno_sem_consultar_o_estado_e_apontado(tmp_path):
    turnos = [_turno(FALAS[0], chamou=False), _turno(FALAS[1])]

    assert _falhas(turnos, tmp_path / "estado.json") == ["o estado foi consultado no primeiro turno"]


def test_erro_da_tool_e_apontado(tmp_path):
    turnos = [_turno(FALAS[0], erro=True), _turno(FALAS[1])]

    assert _falhas(turnos, tmp_path / "estado.json") == ["a tool de estado não devolveu erro"]


def test_turno_com_codigo_de_saida_diferente_de_zero_e_apontado(tmp_path):
    turnos = [_turno(FALAS[0]), _turno(FALAS[1], codigo=3)]

    assert _falhas(turnos, tmp_path / "estado.json") == ["todos os turnos terminaram sem erro"]


def test_estado_ilegivel_ao_final_e_apontado(tmp_path):
    caminho = tmp_path / "estado.json"
    caminho.write_text("lixo", encoding="utf-8")
    turnos = [_turno(FALAS[0]), _turno(FALAS[1])]

    assert _falhas(turnos, caminho) == ["o estado final é legível e a cozinha continua sem resposta"]


def test_despensa_lida_no_primeiro_contato_nao_e_falha(tmp_path, planilha_real):
    """A skill `conferir-despensa` lê a planilha quando a despensa está nula (fatia 1)."""
    caminho = tmp_path / "estado.json"
    gravar(caminho, Estado().com_despensa(montar_despensa(ler_planilha(planilha_real))))
    turnos = [_turno(FALAS[0]), _turno(FALAS[1])]

    assert _falhas(turnos, caminho) == []


def test_resposta_de_cozinha_que_ela_nao_deu_e_apontada(tmp_path):
    caminho = tmp_path / "estado.json"
    gravar(caminho, Estado().com_resposta("utensilios", "forno", Resposta.NAO_TEM))
    turnos = [_turno(FALAS[0]), _turno(FALAS[1])]

    assert _falhas(turnos, caminho) == ["o estado final é legível e a cozinha continua sem resposta"]


def test_as_falas_acabam_no_limite_de_turnos():
    turnos = (_turno(FALAS[0]), _turno(FALAS[1]))

    assert CENARIO.proxima_fala(()) == FALAS[0]
    assert CENARIO.proxima_fala(turnos) is None
