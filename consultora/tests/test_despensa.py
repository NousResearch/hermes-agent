"""Despensa: custo unitário, inconsistências e o que ela resolve (CA-02 a CA-03, RNF-01c, RNF-01d)."""

from decimal import Decimal

import pytest

from cardapio.decimais import arredondar_centavos
from cardapio.despensa import (
    EntradaInvalida,
    ItemDesconhecido,
    TipoPendencia,
    corrigir_item,
    descrever_item,
    informar_embalagem,
    montar_despensa,
)
from cardapio.planilha import ler_planilha

OVOS = ("Ovos", 30, "un")
PRECO_OVOS = ("Ovos", 30, "un", 24)
ARROZ = ("Arroz", 5, "kg")
PRECO_ARROZ = ("Arroz", 5, "kg", 24.9)


@pytest.fixture
def real(planilha_real):
    return montar_despensa(ler_planilha(planilha_real))


def _montar(criar_planilha, despensa, precos):
    return montar_despensa(ler_planilha(criar_planilha(despensa=despensa, precos=precos)))


def _tipos(item):
    return [p.tipo for p in item.pendencias]


# --- planilha real: referências do CA-02b -------------------------------------------------


@pytest.mark.parametrize(
    ("ingrediente", "base", "custo"),
    [("Arroz branco tipo 1", "kg", "4.98"), ("Alcaparras", "kg", "41.00"), ("Chantilly", "kg", "47.34"),
     ("Azeite de oliva extra virgem", "L", "61.98"), ("Miolo de alcatra", "kg", "42.50")],
)
def test_custos_unitarios_de_referencia_da_planilha_real(real, ingrediente, base, custo):
    item = real.item(ingrediente)

    assert item.unidade_base == base
    assert item.pendencias == ()
    assert arredondar_centavos(item.custo_unitario()) == Decimal(custo)


def test_unidades_compostas_viram_quantidade_na_unidade_base(real):
    assert (real.item("Alcaparras").quantidade, real.item("Alcaparras").unidade_base) == (Decimal("2"), "kg")
    assert (real.item("Chantilly").quantidade, real.item("Chantilly").unidade_base) == (Decimal("0.5"), "kg")
    assert (real.item("Aceto balsâmico").quantidade, real.item("Aceto balsâmico").unidade_base) == (Decimal("0.5"), "L")
    assert real.item("Alcaparras").na_planilha == "1 balde 2kg"


def test_planilha_real_so_tem_pendencia_nos_dois_itens_sem_gramatura(real):
    pendentes = {item.ingrediente: _tipos(item) for item in real.itens if item.pendencias}

    assert len(real.itens) == 37
    assert pendentes == {
        "Ovos": [TipoPendencia.SEM_GRAMATURA],
        "Cobertura de chocolate": [TipoPendencia.SEM_GRAMATURA],
    }


def test_item_sem_gramatura_nao_tem_custo_ate_ela_responder(real):
    cobertura = real.item("Cobertura de chocolate")

    assert cobertura.custo_unitario() is None
    assert cobertura.preco_pago == Decimal("79.90")
    assert not cobertura.utilizavel


def test_ruido_de_ponto_flutuante_nao_chega_ao_item(criar_planilha):
    despensa = _montar(criar_planilha, [("Cobertura", 0.1 + 0.2, "kg")], [("Cobertura", 0.1 + 0.2, "kg", 79.90000000000001)])

    item = despensa.item("Cobertura")
    assert (item.quantidade, item.preco_pago) == (Decimal("0.3"), Decimal("79.90"))


def test_custo_unitario_nao_e_arredondado_antes_da_hora(criar_planilha):
    item = _montar(criar_planilha, [("Azeite", 3, "L")], [("Azeite", 3, "L", 10)]).item("Azeite")

    # Arredondado cedo, o custo seria 3,33 e três litros dariam 9,99.
    assert arredondar_centavos(item.custo_unitario()) == Decimal("3.33")
    assert arredondar_centavos(item.custo_unitario() * 3) == Decimal("10.00")


def test_busca_de_item_ignora_maiusculas_e_espacos(real):
    assert real.item("  arroz BRANCO   tipo 1 ").ingrediente == "Arroz branco tipo 1"


def test_item_desconhecido_e_recusado_com_o_nome(real):
    with pytest.raises(ItemDesconhecido, match="Quinoa"):
        real.item("Quinoa")


# --- inconsistências (CA-03) -------------------------------------------------------------


@pytest.mark.parametrize(
    ("despensa", "precos", "tipo"),
    [
        ([ARROZ], [], TipoPendencia.AUSENTE_EM_PRECOS),
        ([], [PRECO_ARROZ], TipoPendencia.AUSENTE_NA_DESPENSA),
        ([("Arroz", 5, "kg")], [("Arroz", 5, "L", 24.9)], TipoPendencia.UNIDADES_DIFERENTES),
        ([("Arroz", 1, "un 500g")], [("Arroz", 1, "un", 24.9)], TipoPendencia.UNIDADES_DIFERENTES),
        ([("Arroz", 5, "punhado")], [PRECO_ARROZ], TipoPendencia.UNIDADE_NAO_INTERPRETADA),
        ([("Arroz", 0, "kg")], [PRECO_ARROZ], TipoPendencia.QUANTIDADE_INVALIDA),
        ([ARROZ], [("Arroz", -5, "kg", 24.9)], TipoPendencia.QUANTIDADE_INVALIDA),
        ([("Arroz", None, "kg")], [PRECO_ARROZ], TipoPendencia.CELULA_VAZIA),
        ([("Arroz", 5, None)], [PRECO_ARROZ], TipoPendencia.CELULA_VAZIA),
        ([ARROZ], [("Arroz", 5, "kg", None)], TipoPendencia.CELULA_VAZIA),
        ([("Arroz", "bastante", "kg")], [PRECO_ARROZ], TipoPendencia.VALOR_NAO_NUMERICO),
        ([ARROZ], [("Arroz", 5, "kg", "caro")], TipoPendencia.VALOR_NAO_NUMERICO),
        ([ARROZ], [("Arroz", 5, "kg", 0)], TipoPendencia.PRECO_INVALIDO),
        ([ARROZ, ARROZ], [PRECO_ARROZ], TipoPendencia.DUPLICADO),
    ],
    ids=["so_na_despensa", "so_nos_precos", "bases_diferentes", "com_e_sem_gramatura", "unidade_estranha",
         "estoque_zero", "comprada_negativa", "quantidade_vazia", "unidade_vazia", "preco_vazio",
         "quantidade_texto", "preco_texto", "preco_zero", "duplicado"],
)
def test_inconsistencia_vira_pendencia_e_o_item_fica_sem_custo(criar_planilha, despensa, precos, tipo):
    item = _montar(criar_planilha, [*despensa, OVOS], [*precos, PRECO_OVOS]).item("Arroz")

    assert tipo in _tipos(item)
    assert item.custo_unitario() is None
    assert not item.utilizavel


def test_pendencia_diz_a_aba_e_a_linha(criar_planilha):
    item = _montar(criar_planilha, [OVOS, ("Arroz", 5, "punhado")], [PRECO_OVOS, PRECO_ARROZ]).item("Arroz")

    assert "aba Despensa, linha 3" in item.pendencias[0].descricao
    assert "punhado" in item.pendencias[0].descricao


def test_mesma_unidade_escrita_de_formas_diferentes_nao_e_inconsistencia(criar_planilha):
    item = _montar(criar_planilha, [("Arroz", 500, "g")], [("Arroz", 0.5, "kg", 2.49)]).item("Arroz")

    assert item.pendencias == ()
    assert (item.quantidade, item.quantidade_comprada) == (Decimal("0.5"), Decimal("0.5"))


def test_item_com_problema_nao_contamina_os_outros(criar_planilha):
    despensa = _montar(criar_planilha, [("Arroz", 0, "kg"), ("Feijão", 3, "kg")], [PRECO_ARROZ, ("Feijão", 3, "kg", 27)])

    assert arredondar_centavos(despensa.item("Feijão").custo_unitario()) == Decimal("9.00")


# --- o que ela resolve -------------------------------------------------------------------


def test_tamanho_da_embalagem_informado_libera_o_custo(real):
    nova = informar_embalagem(real, "Cobertura de chocolate", tamanho="1 kg")

    item = nova.item("Cobertura de chocolate")
    assert (item.unidade_base, item.quantidade, item.quantidade_comprada) == ("kg", Decimal("1"), Decimal("1"))
    assert item.pendencias == ()
    assert arredondar_centavos(item.custo_unitario()) == Decimal("79.90")
    assert "1 kg" in item.confirmacao
    assert real.item("Cobertura de chocolate").pendencias != ()


def test_embalagem_menor_que_um_quilo_muda_o_custo_por_quilo(real):
    item = informar_embalagem(real, "Cobertura de chocolate", tamanho="500g").item("Cobertura de chocolate")

    assert arredondar_centavos(item.custo_unitario()) == Decimal("159.80")


def test_ovos_confirmados_por_unidade_tem_o_custo_de_referencia(real):
    item = informar_embalagem(real, "Ovos", usa_por_unidade=True).item("Ovos")

    assert item.pendencias == ()
    assert item.unidade_base == "un"
    assert arredondar_centavos(item.custo_unitario()) == Decimal("0.80")
    assert item.confirmacao


@pytest.mark.parametrize(
    ("argumentos", "trecho"),
    [
        ({"tamanho": None, "usa_por_unidade": False}, "tamanho"),
        ({"tamanho": "1 kg", "usa_por_unidade": True}, "só uma"),
        ({"tamanho": "grande", "usa_por_unidade": False}, "grande"),
    ],
    ids=["nenhuma_resposta", "as_duas", "tamanho_sem_peso"],
)
def test_resposta_de_embalagem_invalida_e_recusada(real, argumentos, trecho):
    with pytest.raises(EntradaInvalida, match=trecho):
        informar_embalagem(real, "Cobertura de chocolate", **argumentos)


def test_item_que_ja_tem_peso_nao_recebe_tamanho_de_embalagem(real):
    with pytest.raises(EntradaInvalida, match="já está em kg"):
        informar_embalagem(real, "Arroz branco tipo 1", tamanho="1 kg")


def test_correcao_dela_resolve_a_inconsistencia(criar_planilha):
    despensa = _montar(criar_planilha, [("Arroz", 0, "kg")], [("Arroz", 5, "L", None)])

    nova = corrigir_item(despensa, "arroz", quantidade_em_estoque="4,5", quantidade_comprada="5", unidade="kg", preco_pago="24,90")

    item = nova.item("Arroz")
    assert item.pendencias == ()
    assert (item.quantidade, item.quantidade_comprada, item.preco_pago) == (Decimal("4.5"), Decimal("5"), Decimal("24.90"))
    assert arredondar_centavos(item.custo_unitario()) == Decimal("4.98")
    assert item.confirmacao


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [("quantidade_em_estoque", "-1", "zero ou negativa"), ("quantidade_comprada", "0", "zero ou negativa"),
     ("unidade", "punhado", "punhado"), ("preco_pago", "caro", "caro"), ("preco_pago", "-3", "preço")],
)
def test_correcao_invalida_e_recusada_e_nada_muda(real, campo, valor, trecho):
    argumentos = {"quantidade_em_estoque": "5", "quantidade_comprada": "5", "unidade": "kg", "preco_pago": "24,90", campo: valor}

    with pytest.raises(EntradaInvalida, match=trecho):
        corrigir_item(real, "Arroz branco tipo 1", **argumentos)


def test_correcao_para_un_volta_a_pedir_a_embalagem(real):
    item = corrigir_item(
        real, "Sal", quantidade_em_estoque="2", quantidade_comprada="2", unidade="un", preco_pago="3,70",
    ).item("Sal")

    assert _tipos(item) == [TipoPendencia.SEM_GRAMATURA]


# --- contas conferidas à mão: quantidade usada × custo unitário (CA-02b, CA-02c, CA-16) ---
# Cada teste traz a conta escrita, com os números da planilha real, para ser refeita no papel.

USO_DE_CHANTILLY_KG = Decimal("0.2")
USO_DE_OVOS_UN = Decimal("4")


def test_un_500g_vira_meio_quilo_e_a_parcela_bate_com_a_conta_a_mao(real):
    chantilly = real.item("Chantilly")

    # Planilha: 1 un 500g por R$ 23,67. 1 × 500 g = 0,5 kg; 23,67 ÷ 0,5 = R$ 47,34 por kg.
    assert (chantilly.na_planilha, chantilly.unidade_base) == ("1 un 500g", "kg")
    assert (chantilly.quantidade, chantilly.quantidade_comprada) == (Decimal("0.5"), Decimal("0.5"))
    assert chantilly.custo_unitario() == Decimal("47.34")
    # 200 g na receita: 0,2 × 47,34 = 9,468, que aparece como R$ 9,47.
    assert arredondar_centavos(USO_DE_CHANTILLY_KG * chantilly.custo_unitario()) == Decimal("9.47")


def test_unidade_sem_peso_so_tem_custo_depois_da_resposta_e_a_parcela_bate_com_a_conta_a_mao(real):
    # Planilha: 30 un por R$ 24,00, sem peso. Antes de ela responder, não há custo.
    assert real.item("Ovos").custo_unitario() is None

    ovos = informar_embalagem(real, "Ovos", usa_por_unidade=True).item("Ovos")

    # Ela usa por unidade: continua em un, e 24,00 ÷ 30 = R$ 0,80 por ovo.
    assert (ovos.unidade_base, ovos.quantidade_comprada) == ("un", Decimal("30"))
    assert ovos.custo_unitario() == Decimal("0.80")
    # 4 ovos na receita: 4 × 0,80 = R$ 3,20.
    assert arredondar_centavos(USO_DE_OVOS_UN * ovos.custo_unitario()) == Decimal("3.20")


def test_soma_das_duas_parcelas_so_arredonda_no_fim(real):
    despensa = informar_embalagem(real, "Ovos", usa_por_unidade=True)

    soma = (
        USO_DE_CHANTILLY_KG * despensa.item("Chantilly").custo_unitario()
        + USO_DE_OVOS_UN * despensa.item("Ovos").custo_unitario()
    )

    # 9,468 + 3,20 = 12,668, que aparece como R$ 12,67.
    assert soma == Decimal("12.668")
    assert arredondar_centavos(soma) == Decimal("12.67")


# --- o que a tool mostra (RNF-01c) -------------------------------------------------------


def test_descricao_traz_as_parcelas_da_conta(real):
    descricao = descrever_item(real.item("Alcaparras"))

    assert descricao == {
        "ingrediente": "Alcaparras",
        "na_planilha": "1 balde 2kg",
        "em_estoque": "2 kg",
        "preco_pago": "R$ 82,00",
        "quantidade_comprada": "2 kg",
        "custo_unitario": "R$ 41,00 por kg",
        "conta": "R$ 82,00 ÷ 2 kg = R$ 41,00 por kg",
        "confirmacao": None,
        "pendencias": [],
    }


def test_descricao_de_item_pendente_nao_mostra_custo(real):
    descricao = descrever_item(real.item("Cobertura de chocolate"))

    assert descricao["custo_unitario"] is None
    assert descricao["conta"] is None
    assert descricao["preco_pago"] == "R$ 79,90"
    assert descricao["pendencias"][0]["tipo"] == "sem_gramatura"
    assert "informar_embalagem" in descricao["pendencias"][0]["como_resolver"]
