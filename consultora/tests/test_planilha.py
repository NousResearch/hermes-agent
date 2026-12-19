"""Leitura do .xlsx: o que entra no núcleo e as falhas do arquivo (CA-01, RNF-08)."""

import pytest

from cardapio.planilha import PlanilhaInvalida, ler_planilha

from conftest import CABECALHO_DESPENSA, CABECALHO_PRECOS


def test_planilha_real_tem_37_linhas_em_cada_aba(planilha_real):
    planilha = ler_planilha(planilha_real)

    assert len(planilha.despensa) == 37
    assert len(planilha.precos) == 37
    primeira = planilha.precos[0]
    assert (primeira.ingrediente, primeira.quantidade, primeira.unidade, primeira.preco, primeira.onde) == (
        "Arroz branco tipo 1", 5, "kg", 24.9, "aba Precos, linha 2",
    )


def test_linhas_totalmente_vazias_sao_ignoradas(criar_planilha):
    caminho = criar_planilha(
        despensa=[("Arroz", 5, "kg"), (None, None, None), ("Feijão", 1, "kg")],
        precos=[("Arroz", 5, "kg", 24.9), ("Feijão", 1, "kg", 9.6)],
    )

    assert [linha.ingrediente for linha in ler_planilha(caminho).despensa] == ["Arroz", "Feijão"]


def test_arquivo_inexistente_falha_com_o_caminho_na_mensagem(tmp_path):
    with pytest.raises(PlanilhaInvalida, match="nao-existe.xlsx"):
        ler_planilha(tmp_path / "nao-existe.xlsx")


def test_arquivo_que_nao_e_xlsx_falha(tmp_path):
    caminho = tmp_path / "despensa.csv"
    caminho.write_text("Ingrediente;Quantidade\n", encoding="utf-8")

    with pytest.raises(PlanilhaInvalida, match="xlsx"):
        ler_planilha(caminho)


def test_xlsx_corrompido_falha(tmp_path):
    caminho = tmp_path / "despensa.xlsx"
    caminho.write_bytes(b"isto nao e um xlsx")

    with pytest.raises(PlanilhaInvalida, match="não pôde ser aberto"):
        ler_planilha(caminho)


def test_aba_ausente_e_nomeada_na_mensagem(criar_planilha):
    caminho = criar_planilha(abas={"Despensa": [CABECALHO_DESPENSA, ("Arroz", 5, "kg")]})

    with pytest.raises(PlanilhaInvalida, match="Precos"):
        ler_planilha(caminho)


def test_coluna_ausente_e_nomeada_na_mensagem(criar_planilha):
    caminho = criar_planilha(abas={
        "Despensa": [CABECALHO_DESPENSA, ("Arroz", 5, "kg")],
        "Precos": [CABECALHO_PRECOS[:3], ("Arroz", 5, "kg")],
    })

    with pytest.raises(PlanilhaInvalida, match="Preço"):
        ler_planilha(caminho)


def test_linha_com_valores_e_sem_nome_do_ingrediente_falha_com_aba_e_linha(criar_planilha):
    caminho = criar_planilha(despensa=[("Arroz", 5, "kg"), (None, 2, "kg")], precos=[("Arroz", 5, "kg", 24.9)])

    with pytest.raises(PlanilhaInvalida, match="aba Despensa, linha 3"):
        ler_planilha(caminho)


def test_planilha_sem_nenhum_ingrediente_falha(criar_planilha):
    with pytest.raises(PlanilhaInvalida, match="nenhum ingrediente"):
        ler_planilha(criar_planilha())
