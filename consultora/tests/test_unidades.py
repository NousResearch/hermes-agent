"""Normalização de unidades para kg, L ou un (CA-02b, CA-02c)."""

from decimal import Decimal

import pytest

from cardapio.unidades import UnidadeDesconhecida, interpretar_tamanho, interpretar_unidade


@pytest.mark.parametrize(
    ("texto", "base", "fator"),
    [
        ("kg", "kg", "1"),
        ("g", "kg", "0.001"),
        ("L", "L", "1"),
        ("ml", "L", "0.001"),
        ("balde 2kg", "kg", "2"),
        ("un 500g", "kg", "0.5"),
        ("un 400g", "kg", "0.4"),
        ("un 500ml", "L", "0.5"),
        ("un 100ml", "L", "0.1"),
        ("  UN  500 G ", "kg", "0.5"),
        ("pacote 1,5kg", "kg", "1.5"),
    ],
)
def test_unidade_vira_base_e_fator(texto, base, fator):
    unidade = interpretar_unidade(texto)

    assert (unidade.base, unidade.fator, unidade.sem_gramatura) == (base, Decimal(fator), False)


def test_un_sozinho_e_unidade_sem_gramatura():
    unidade = interpretar_unidade("un")

    assert (unidade.base, unidade.fator, unidade.sem_gramatura) == ("un", Decimal(1), True)


@pytest.mark.parametrize("texto", ["", "punhado", "2kg balde", "un 0g", "un 500", "kg kg", None, 3])
def test_unidade_que_nao_se_interpreta_e_recusada(texto):
    with pytest.raises(UnidadeDesconhecida):
        interpretar_unidade(texto)


@pytest.mark.parametrize(
    ("texto", "base", "fator"),
    [("1 kg", "kg", "1"), ("500g", "kg", "0.5"), ("1,05 kg", "kg", "1.05"), ("400 ml", "L", "0.4")],
)
def test_tamanho_de_embalagem_informado_por_ela(texto, base, fator):
    tamanho = interpretar_tamanho(texto)

    assert (tamanho.base, tamanho.fator) == (base, Decimal(fator))


@pytest.mark.parametrize("texto", ["grande", "1 un", "kg", "0 kg", "-1 kg", ""])
def test_tamanho_sem_peso_nem_volume_e_recusado(texto):
    with pytest.raises(UnidadeDesconhecida):
        interpretar_tamanho(texto)
