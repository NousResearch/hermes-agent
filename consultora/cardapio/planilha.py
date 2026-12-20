"""Leitura do .xlsx da despensa: tira as linhas do arquivo, sem interpretar (CA-01).

O que é problema do arquivo (não abre, falta aba ou coluna) vira `PlanilhaInvalida`.
O que é problema de um ingrediente é resolvido em `cardapio.despensa`, item a item.
"""

from __future__ import annotations

import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path

import openpyxl
from openpyxl.utils.exceptions import InvalidFileException

from cardapio.erros import PlanilhaInvalida

EXTENSAO = ".xlsx"
ABA_DESPENSA = "Despensa"
ABA_PRECOS = "Precos"
# Campo -> começo do cabeçalho da coluna, como está na planilha.
COLUNAS_DA_DESPENSA = {"ingrediente": "Ingrediente", "quantidade": "Quantidade", "unidade": "Unidade"}
COLUNAS_DOS_PRECOS = {**COLUNAS_DA_DESPENSA, "preco": "Preço"}


@dataclass(frozen=True)
class Linha:
    # Onde a linha está, para a mensagem a ela: "aba Despensa, linha 3" (RNF-03).
    onde: str
    ingrediente: str
    quantidade: object
    unidade: object
    preco: object = None


@dataclass(frozen=True)
class Planilha:
    caminho: Path
    despensa: tuple[Linha, ...]
    precos: tuple[Linha, ...]


def _sem_acento(texto: object) -> str:
    decomposto = unicodedata.normalize("NFKD", str(texto or ""))
    return "".join(c for c in decomposto if not unicodedata.combining(c)).strip().casefold()


def _vazia(celula: object) -> bool:
    return celula is None or (isinstance(celula, str) and not celula.strip())


def _posicoes(cabecalho: tuple[object, ...], colunas: dict[str, str], aba: str) -> dict[str, int]:
    titulos = [_sem_acento(celula) for celula in cabecalho]
    posicoes = {}
    for campo, rotulo in colunas.items():
        achadas = [i for i, titulo in enumerate(titulos) if titulo.startswith(_sem_acento(rotulo))]
        if not achadas:
            raise PlanilhaInvalida(f"A aba {aba} não tem a coluna '{rotulo}'.")
        posicoes[campo] = achadas[0]
    return posicoes


def _ler_aba(livro: openpyxl.Workbook, aba: str, colunas: dict[str, str]) -> tuple[Linha, ...]:
    if aba not in livro.sheetnames:
        raise PlanilhaInvalida(f"A planilha não tem a aba {aba}. Abas encontradas: {', '.join(livro.sheetnames)}.")
    linhas = list(livro[aba].iter_rows(values_only=True))
    if not linhas:
        raise PlanilhaInvalida(f"A aba {aba} está vazia.")
    posicoes = _posicoes(linhas[0], colunas, aba)
    lidas = []
    for numero, celulas in enumerate(linhas[1:], start=2):
        valores = {campo: celulas[i] if i < len(celulas) else None for campo, i in posicoes.items()}
        if all(_vazia(valor) for valor in valores.values()):
            continue
        onde = f"aba {aba}, linha {numero}"
        if _vazia(valores["ingrediente"]):
            raise PlanilhaInvalida(f"Há valores sem o nome do ingrediente na {onde}. Preencha o nome ou apague a linha.")
        lidas.append(Linha(onde=onde, **{**valores, "ingrediente": str(valores["ingrediente"]).strip()}))
    return tuple(lidas)


def ler_planilha(caminho: Path) -> Planilha:
    if not caminho.is_file():
        raise PlanilhaInvalida(f"Não encontrei a planilha da despensa em {caminho}.")
    if caminho.suffix.lower() != EXTENSAO:
        raise PlanilhaInvalida(f"O arquivo {caminho.name} não é uma planilha {EXTENSAO}.")
    try:
        livro = openpyxl.load_workbook(caminho, read_only=True, data_only=True)
    except (InvalidFileException, zipfile.BadZipFile, OSError, KeyError, ValueError) as erro:
        raise PlanilhaInvalida(f"O arquivo {caminho.name} não pôde ser aberto como planilha ({type(erro).__name__}).") from erro
    try:
        despensa = _ler_aba(livro, ABA_DESPENSA, COLUNAS_DA_DESPENSA)
        precos = _ler_aba(livro, ABA_PRECOS, COLUNAS_DOS_PRECOS)
    finally:
        livro.close()
    if not despensa and not precos:
        raise PlanilhaInvalida(f"A planilha {caminho.name} não tem nenhum ingrediente.")
    return Planilha(caminho, despensa, precos)
