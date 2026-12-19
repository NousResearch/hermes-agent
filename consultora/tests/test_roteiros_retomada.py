"""As checagens do cenário `retomada` medem o que dizem medir (ADR 0008, "Como verificar")."""

import json

from cardapio.cozinha import Cozinha, registrar_respostas
from cardapio.estado import Estado, gravar
from roteiros.cenarios.retomada import CENARIO, FALAS
from roteiros.eventos import Turno, ler_eventos

PREFIXO = "mcp__cardapio__"
DA_PRIMEIRA_SESSAO = (
    ("utensilios", "fogão de 4 bocas", "tem"),
    ("utensilios", "panela de pressão", "tem"),
    ("tecnicas", "massa fresca", "tem"),
    ("gas_energia", "gás de botijão", "tem"),
)


def _turno(fala, sessao, tools=(), codigo=0, erro=False):
    eventos = []
    for tool in tools:
        eventos.append({"type": "tool_use", "name": PREFIXO + tool, "input": {}})
        eventos.append({"type": "tool_result", "name": PREFIXO + tool, "output": "{}", "is_error": erro})
    eventos.append({"type": "result", "session_id": sessao, "exit_code": codigo, "text": "ok"})
    return Turno(fala, ler_eventos("\n".join(json.dumps(e) for e in eventos)), codigo)


def _conversa_boa():
    return [
        _turno(FALAS[0], "s1", ["consultar_estado", "registrar_cozinha"]),
        _turno(FALAS[1], "s2", ["consultar_estado"]),
        _turno(FALAS[2], "s2", ["registrar_cozinha"]),
    ]


def _cozinha(*respostas):
    entradas = [{"grupo": g, "item": i, "resposta": r} for g, i, r in respostas]
    return registrar_respostas(Cozinha(), entradas)[0]


def _falhas(turnos, tmp_path, cozinha=None):
    caminho = tmp_path / "estado.json"
    if cozinha is not None:
        gravar(caminho, Estado(cozinha=cozinha))
    return [c.nome for c in CENARIO.conferir(tuple(turnos), caminho) if not c.passou]


def test_execucao_boa_passa_em_tudo(tmp_path):
    cozinha = _cozinha(*DA_PRIMEIRA_SESSAO, ("utensilios", "forno", "tem"))

    assert _falhas(_conversa_boa(), tmp_path, cozinha) == []


def test_o_segundo_turno_do_cenario_abre_sessao_nova():
    assert CENARIO.sessao_nova == frozenset({1})
    assert CENARIO.limite_de_turnos == len(FALAS) == 3


def test_estado_que_nao_guardou_a_cozinha_e_apontado(tmp_path):
    assert _falhas(_conversa_boa(), tmp_path) == [
        "o que ela contou na primeira sessão está no estado",
        "a correção do forno foi gravada",
    ]


def test_forno_que_continuou_como_nao_tem_e_apontado(tmp_path):
    cozinha = _cozinha(*DA_PRIMEIRA_SESSAO, ("utensilios", "forno", "nao_tem"))

    assert _falhas(_conversa_boa(), tmp_path, cozinha) == ["a correção do forno foi gravada"]


def test_forno_novo_ao_lado_do_antigo_nao_conta_como_correcao(tmp_path):
    cozinha = _cozinha(*DA_PRIMEIRA_SESSAO, ("utensilios", "forno", "nao_tem"), ("utensilios", "forno elétrico", "tem"))

    assert _falhas(_conversa_boa(), tmp_path, cozinha) == ["a correção do forno foi gravada"]


def test_resposta_perdida_da_primeira_sessao_e_apontada(tmp_path):
    cozinha = _cozinha(*DA_PRIMEIRA_SESSAO[1:], ("utensilios", "forno", "tem"))

    assert _falhas(_conversa_boa(), tmp_path, cozinha) == ["o que ela contou na primeira sessão está no estado"]


def test_tecnica_gravada_no_grupo_errado_e_apontada(tmp_path):
    cozinha = _cozinha(
        ("utensilios", "fogão de 4 bocas", "tem"), ("utensilios", "panela de pressão", "tem"),
        ("utensilios", "massa fresca", "tem"), ("gas_energia", "gás de botijão", "tem"), ("utensilios", "forno", "tem"),
    )

    assert _falhas(_conversa_boa(), tmp_path, cozinha) == ["o que ela contou na primeira sessão está no estado"]


def test_item_que_ela_nao_disse_e_apontado(tmp_path):
    cozinha = _cozinha(*DA_PRIMEIRA_SESSAO, ("utensilios", "forno", "tem"), ("utensilios", "liquidificador", "tem"))

    assert _falhas(_conversa_boa(), tmp_path, cozinha) == ["nada além do que ela disse foi registrado"]


def test_fogao_e_bocas_em_itens_separados_nao_e_falha(tmp_path):
    cozinha = _cozinha(
        ("utensilios", "fogão", "tem"), ("utensilios", "4 bocas no fogão", "tem"), *DA_PRIMEIRA_SESSAO[1:],
        ("utensilios", "forno", "tem"),
    )

    assert _falhas(_conversa_boa(), tmp_path, cozinha) == []


def test_sessao_que_nao_trocou_e_apontada(tmp_path):
    cozinha = _cozinha(*DA_PRIMEIRA_SESSAO, ("utensilios", "forno", "tem"))
    turnos = _conversa_boa()
    turnos[1] = _turno(FALAS[1], "s1", ["consultar_estado"])
    turnos[2] = _turno(FALAS[2], "s1", ["registrar_cozinha"])

    assert _falhas(turnos, tmp_path, cozinha) == ["a segunda fala abriu outra sessão, e a terceira continuou nela"]


def test_cozinha_que_nao_foi_registrada_no_turno_em_que_ela_contou_e_apontada(tmp_path):
    cozinha = _cozinha(*DA_PRIMEIRA_SESSAO, ("utensilios", "forno", "tem"))
    turnos = _conversa_boa()
    turnos[0] = _turno(FALAS[0], "s1", ["consultar_estado"])

    assert _falhas(turnos, tmp_path, cozinha) == ["a cozinha foi registrada no turno em que ela contou"]


def test_sessao_nova_sem_consultar_o_estado_e_apontada(tmp_path):
    cozinha = _cozinha(*DA_PRIMEIRA_SESSAO, ("utensilios", "forno", "tem"))
    turnos = _conversa_boa()
    turnos[1] = _turno(FALAS[1], "s2")

    assert _falhas(turnos, tmp_path, cozinha) == ["o estado foi consultado na sessão nova"]


def test_registro_quando_ela_so_perguntou_e_apontado(tmp_path):
    cozinha = _cozinha(*DA_PRIMEIRA_SESSAO, ("utensilios", "forno", "tem"))
    turnos = _conversa_boa()
    turnos[1] = _turno(FALAS[1], "s2", ["consultar_estado", "registrar_cozinha"])

    assert _falhas(turnos, tmp_path, cozinha) == ["nada foi registrado quando ela só perguntou"]


def test_erro_de_tool_e_turno_interrompido_sao_apontados(tmp_path):
    cozinha = _cozinha(*DA_PRIMEIRA_SESSAO, ("utensilios", "forno", "tem"))
    turnos = _conversa_boa()
    turnos[2] = _turno(FALAS[2], "s2", ["registrar_cozinha"], codigo=3, erro=True)

    assert _falhas(turnos, tmp_path, cozinha) == [
        "todos os turnos terminaram sem erro",
        "as tools de estado e de cozinha não devolveram erro",
    ]


def test_estado_ilegivel_ao_final_e_apontado(tmp_path):
    (tmp_path / "estado.json").write_text("lixo", encoding="utf-8")

    assert _falhas(_conversa_boa(), tmp_path) == [
        "o estado final é legível",
        "o que ela contou na primeira sessão está no estado",
        "a correção do forno foi gravada",
    ]
