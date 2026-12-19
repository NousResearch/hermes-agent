"""Apoio dos testes: a planilha real e planilhas montadas para cada caso."""

from pathlib import Path

import openpyxl
import pytest

PLANILHA_REAL = Path(__file__).resolve().parents[2] / "docs" / "despensa_dona_maria.xlsx"
CABECALHO_DESPENSA = ("Ingrediente", "Quantidade em estoque", "Unidade")
CABECALHO_PRECOS = ("Ingrediente", "Quantidade comprada", "Unidade", "Preço total pago (R$)")


@pytest.fixture
def planilha_real() -> Path:
    return PLANILHA_REAL


@pytest.fixture
def criar_planilha(tmp_path):
    """Grava um .xlsx com as linhas dadas. `abas` troca o conteúdo inteiro do arquivo."""

    def criar(despensa=(), precos=(), abas=None, nome="despensa.xlsx") -> Path:
        conteudo = abas if abas is not None else {
            "Despensa": [CABECALHO_DESPENSA, *despensa],
            "Precos": [CABECALHO_PRECOS, *precos],
        }
        livro = openpyxl.Workbook()
        livro.remove(livro.active)
        for titulo, linhas in conteudo.items():
            aba = livro.create_sheet(titulo)
            for linha in linhas:
                aba.append(list(linha))
        caminho = tmp_path / nome
        livro.save(caminho)
        return caminho

    return criar
