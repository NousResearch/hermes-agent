"""Contratos do estado da cozinha: quatro grupos, três valores, gravar e corrigir (CA-07, CA-10c)."""

import pytest

from cardapio.cozinha import GRUPOS, Cozinha, Resposta, descrever_cozinha, registrar_respostas
from cardapio.erros import EntradaInvalida


def _r(grupo, item, resposta):
    return {"grupo": grupo, "item": item, "resposta": resposta}


def _registrar(cozinha, *respostas):
    return registrar_respostas(cozinha, list(respostas))


# --- os três valores ---------------------------------------------------------------------


def test_os_quatro_grupos_sao_os_do_ca_07():
    assert set(GRUPOS) == {"utensilios", "tecnicas", "gas_energia", "geladeira_tempo"}


def test_item_nunca_perguntado_e_nao_respondido_nunca_tem():
    assert Cozinha().resposta("utensilios", "forno") is Resposta.NAO_RESPONDIDO


def test_registrar_tem_e_nao_tem_em_grupos_diferentes():
    cozinha, _ = _registrar(
        Cozinha(),
        _r("utensilios", "fogão de 4 bocas", "tem"),
        _r("utensilios", "forno", "nao_tem"),
        _r("tecnicas", "massa fresca", "tem"),
        _r("gas_energia", "gás de botijão", "tem"),
        _r("geladeira_tempo", "espaço na geladeira para porcionar", "nao_tem"),
    )

    assert cozinha.resposta("utensilios", "fogão de 4 bocas") is Resposta.TEM
    assert cozinha.resposta("utensilios", "forno") is Resposta.NAO_TEM
    assert cozinha.resposta("tecnicas", "massa fresca") is Resposta.TEM
    assert cozinha.resposta("gas_energia", "gás de botijão") is Resposta.TEM
    assert cozinha.resposta("geladeira_tempo", "espaço na geladeira para porcionar") is Resposta.NAO_TEM


def test_o_que_ela_nao_disse_continua_nao_respondido():
    cozinha, _ = _registrar(Cozinha(), _r("utensilios", "forno", "nao_tem"))

    assert cozinha.resposta("utensilios", "panela de pressão") is Resposta.NAO_RESPONDIDO
    assert cozinha.resposta("tecnicas", "forno") is Resposta.NAO_RESPONDIDO


def test_registrar_nao_altera_a_cozinha_de_origem():
    origem = Cozinha()

    _registrar(origem, _r("utensilios", "forno", "tem"))

    assert origem == Cozinha()


# --- o mesmo item, escrito de outro jeito ------------------------------------------------


@pytest.mark.parametrize("escrita", ["Panela de Pressão", "  panela   de pressão ", "panela de pressao", "PANELA DE PRESSÃO"])
def test_maiuscula_espaco_e_acento_nao_criam_outro_item(escrita):
    cozinha, _ = _registrar(Cozinha(), _r("utensilios", "panela de pressão", "tem"))

    corrigida, _ = _registrar(cozinha, _r("utensilios", escrita, "nao_tem"))

    assert corrigida.utensilios == {"panela de pressão": Resposta.NAO_TEM}
    assert corrigida.resposta("utensilios", escrita) is Resposta.NAO_TEM


def test_o_nome_e_guardado_em_minusculas_e_sem_espaco_sobrando():
    cozinha, _ = _registrar(Cozinha(), _r("utensilios", "  Air   Fryer ", "tem"))

    assert cozinha.utensilios == {"air fryer": Resposta.TEM}


# --- corrigir (CA-10b, a parte do estado) ------------------------------------------------


def test_correcao_sobrescreve_e_devolve_a_resposta_anterior():
    cozinha, _ = _registrar(Cozinha(), _r("utensilios", "forno", "nao_tem"))

    corrigida, registros = _registrar(cozinha, _r("utensilios", "forno", "tem"))

    assert corrigida.resposta("utensilios", "forno") is Resposta.TEM
    assert (registros[0].anterior, registros[0].resposta) == (Resposta.NAO_TEM, Resposta.TEM)


def test_primeira_resposta_tem_anterior_nao_respondido():
    _, registros = _registrar(Cozinha(), _r("utensilios", "forno", "tem"))

    assert registros[0].anterior is Resposta.NAO_RESPONDIDO


def test_voltar_para_nao_respondido_retira_o_item():
    cozinha, _ = _registrar(Cozinha(), _r("utensilios", "forno", "tem"))

    desfeita, registros = _registrar(cozinha, _r("utensilios", "forno", "nao_respondido"))

    assert desfeita == Cozinha()
    assert registros[0].anterior is Resposta.TEM


# --- entrada inválida não grava nada (RNF-01d) -------------------------------------------


@pytest.mark.parametrize(
    ("respostas", "trecho"),
    [
        ([], "nenhuma resposta"),
        ("forno: tem", "lista"),
        (["forno"], "grupo"),
        ([{"grupo": "eletrodomesticos", "item": "forno", "resposta": "tem"}], "eletrodomesticos"),
        ([{"grupo": "utensilios", "item": "forno", "resposta": "talvez"}], "talvez"),
        ([{"grupo": "utensilios", "item": "forno", "resposta": True}], "resposta"),
        ([{"grupo": "utensilios", "item": "   ", "resposta": "tem"}], "nome"),
        ([{"grupo": "utensilios", "item": 4, "resposta": "tem"}], "nome"),
        ([{"grupo": "utensilios", "item": "forno"}], "resposta"),
        ([{"grupo": "utensilios", "item": "forno", "resposta": "tem", "certeza": "alta"}], "certeza"),
        ([{"grupo": "utensilios", "item": "x" * 81, "resposta": "tem"}], "curto"),
    ],
    ids=[
        "lista_vazia", "texto_no_lugar_da_lista", "entrada_que_nao_e_objeto", "grupo_desconhecido",
        "valor_fora_dos_tres", "resposta_que_nao_e_texto", "item_em_branco", "item_que_nao_e_texto",
        "sem_resposta", "campo_desconhecido", "item_longo_demais",
    ],
)
def test_entrada_invalida_e_recusada_com_mensagem_clara(respostas, trecho):
    with pytest.raises(EntradaInvalida, match=trecho):
        registrar_respostas(Cozinha(), respostas)


def test_grupo_desconhecido_lista_os_quatro_grupos():
    with pytest.raises(EntradaInvalida) as erro:
        _registrar(Cozinha(), _r("eletro", "forno", "tem"))

    for grupo in GRUPOS:
        assert grupo in str(erro.value)


def test_uma_entrada_invalida_recusa_o_lote_inteiro():
    with pytest.raises(EntradaInvalida, match="talvez"):
        _registrar(Cozinha(), _r("utensilios", "forno", "tem"), _r("utensilios", "batedeira", "talvez"))


def test_o_mesmo_item_duas_vezes_na_mesma_chamada_e_recusado():
    with pytest.raises(EntradaInvalida, match="mais de uma vez"):
        _registrar(Cozinha(), _r("utensilios", "forno", "tem"), _r("utensilios", "Forno", "nao_tem"))


def test_item_ja_registrado_em_outro_grupo_e_recusado_com_o_grupo_certo():
    cozinha, _ = _registrar(Cozinha(), _r("utensilios", "forno", "nao_tem"))

    with pytest.raises(EntradaInvalida, match="utensilios"):
        _registrar(cozinha, _r("gas_energia", "forno", "tem"))


def test_o_mesmo_item_em_dois_grupos_na_mesma_chamada_e_recusado():
    with pytest.raises(EntradaInvalida, match="mais de uma vez"):
        _registrar(Cozinha(), _r("utensilios", "forno", "tem"), _r("gas_energia", "forno", "tem"))


# --- mostrar o que já sabe (CA-10c) ------------------------------------------------------


def test_descricao_separa_tem_e_nao_tem_por_grupo_com_nome_legivel():
    cozinha, _ = _registrar(
        Cozinha(),
        _r("utensilios", "fogão de 4 bocas", "tem"),
        _r("utensilios", "forno", "nao_tem"),
        _r("tecnicas", "massa fresca", "tem"),
    )

    descricao = descrever_cozinha(cozinha)

    assert [g["grupo"] for g in descricao] == list(GRUPOS)
    utensilios, tecnicas, gas, geladeira = descricao
    assert utensilios == {
        "grupo": "utensilios", "nome": "utensílios e equipamentos", "tem": ["fogão de 4 bocas"], "nao_tem": ["forno"],
    }
    assert (tecnicas["tem"], tecnicas["nao_tem"]) == (["massa fresca"], [])
    assert (gas["tem"], gas["nao_tem"], geladeira["tem"], geladeira["nao_tem"]) == ([], [], [], [])


def test_descricao_nao_lista_item_marcado_como_nao_respondido():
    """Um arquivo editado à mão pode trazer o valor explícito; continua não sendo resposta."""
    cozinha = Cozinha(utensilios={"forno": Resposta.NAO_RESPONDIDO})

    assert descrever_cozinha(cozinha)[0]["tem"] == []
    assert descrever_cozinha(cozinha)[0]["nao_tem"] == []
