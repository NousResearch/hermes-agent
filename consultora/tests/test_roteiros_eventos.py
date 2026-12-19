"""Contratos da leitura dos eventos dos roteiros (ADR 0008)."""

import json

import pytest

from roteiros.eventos import SaidaInvalida, Turno, chamadas, e_a_tool, ler_eventos, resultados


def _linhas(*objetos):
    return "\n".join(json.dumps(o) for o in objetos) + "\n"


SAIDA = _linhas(
    {"type": "system", "subtype": "init", "session_id": ""},
    {"type": "tool_use", "name": "mcp__cardapio__consultar_estado", "input": {}},
    {"type": "tool_result", "name": "mcp__cardapio__consultar_estado", "output": "{}", "is_error": False},
    {"type": "tool_use", "name": "web_search", "input": {"query": "feijoada"}},
    {"type": "text", "text": "Olá"},
    {"type": "result", "session_id": "abc123", "exit_code": 0, "text": "Olá"},
)


@pytest.mark.parametrize(
    "nome",
    ["consultar_estado", "mcp__cardapio__consultar_estado", "mcp_cardapio_consultar_estado"],
)
def test_tool_e_reconhecida_com_qualquer_prefixo(nome):
    assert e_a_tool(nome, "consultar_estado")


@pytest.mark.parametrize("nome", ["web_search", "reconsultar_estado", "consultar_estado_antigo", ""])
def test_outra_tool_nao_e_confundida(nome):
    assert not e_a_tool(nome, "consultar_estado")


def test_chamadas_e_resultados_filtram_pela_tool():
    eventos = ler_eventos(SAIDA)

    assert len(chamadas(eventos, "consultar_estado")) == 1
    assert len(resultados(eventos, "consultar_estado")) == 1
    assert chamadas(eventos, "montar_lista_de_compras") == ()


def test_session_id_vem_do_registro_result_e_nao_do_init():
    turno = Turno("oi", ler_eventos(SAIDA), 0)

    assert turno.session_id == "abc123"


def test_turno_sem_registro_result_e_erro():
    turno = Turno("oi", ler_eventos(_linhas({"type": "text", "text": "x"})), 1)

    with pytest.raises(SaidaInvalida):
        _ = turno.resultado


@pytest.mark.parametrize("saida", ["isto nao e json\n", "[1, 2]\n", '{"sem_tipo": 1}\n'])
def test_linha_que_nao_e_evento_e_erro(saida):
    with pytest.raises(SaidaInvalida):
        ler_eventos(saida)
