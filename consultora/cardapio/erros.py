"""Erros que as tools devolvem a ela em linguagem simples (RNF-01d, RNF-08)."""

from __future__ import annotations


class ErroDeDominio(ValueError):
    """A mensagem é escrita para o modelo repassar à Dona Maria."""


class EntradaInvalida(ErroDeDominio):
    """O que a tool recebeu não serve: valor, unidade ou nome de ingrediente."""


class PlanilhaInvalida(ErroDeDominio):
    """O arquivo da despensa não pôde ser lido como planilha de despensa."""
