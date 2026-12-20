"""Dinheiro e quantidades em decimal, com uma regra única de arredondamento (RNF-01b)."""

from decimal import Decimal

import pytest

from cardapio.decimais import (
    ValorInvalido,
    arredondar_centavos,
    dinheiro,
    formatar_numero,
    formatar_reais,
    quantidade,
)


def test_ruido_de_ponto_flutuante_da_planilha_vira_centavos():
    assert dinheiro(79.90000000000001) == Decimal("79.90")


@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [(24.9, "24.90"), (27, "27.00"), ("24,90", "24.90"), ("R$ 1.234,56", "1234.56"), ("9.6", "9.60")],
)
def test_dinheiro_aceita_numero_e_texto_com_virgula(entrada, esperado):
    assert str(dinheiro(entrada)) == esperado


@pytest.mark.parametrize(("entrada", "esperado"), [(0.1 + 0.2, "0.3"), (30, "30"), (1.5, "1.5"), ("0,5", "0.5")])
def test_quantidade_nao_carrega_ruido_nem_zeros_a_direita(entrada, esperado):
    assert str(quantidade(entrada)) == esperado


@pytest.mark.parametrize("entrada", [None, "", "muito", True, float("nan"), float("inf"), [1]])
def test_valor_que_nao_e_numero_e_recusado(entrada):
    with pytest.raises(ValorInvalido):
        quantidade(entrada)


@pytest.mark.parametrize(
    ("valor", "esperado"),
    [("4.985", "4.99"), ("4.984", "4.98"), ("0.005", "0.01"), ("10", "10.00")],
)
def test_arredondamento_e_meio_para_cima_nos_centavos(valor, esperado):
    assert str(arredondar_centavos(Decimal(valor))) == esperado


def test_formatos_de_exibicao_usam_virgula():
    assert formatar_reais(Decimal("4.98")) == "R$ 4,98"
    assert formatar_reais(Decimal("1234.5")) == "R$ 1.234,50"
    assert formatar_numero(Decimal("0.5")) == "0,5"
    assert formatar_numero(Decimal("30")) == "30"
