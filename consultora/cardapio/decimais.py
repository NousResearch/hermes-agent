"""Dinheiro e quantidades em decimal (RNF-01b).

Regra de arredondamento, única: centavos, meio para cima, aplicada só ao valor
exibido. As contas intermediárias guardam o decimal inteiro. O que entra da
planilha ou da resposta dela é limpo do ruído de ponto flutuante na entrada:
preço em centavos, quantidade em seis casas.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Annotated

from pydantic import BeforeValidator

from cardapio.erros import EntradaInvalida

CENTAVO = Decimal("0.01")
MENOR_QUANTIDADE = Decimal("0.000001")
SIMBOLO_DA_MOEDA = "R$"


class ValorInvalido(EntradaInvalida):
    pass


def _recusa_ponto_flutuante(valor: object) -> object:
    if isinstance(valor, float):
        raise ValueError("número em ponto flutuante; use texto decimal")
    return valor


# Campo decimal do estado: no JSON vai como texto e nunca passa por float (ADR 0003).
Dec = Annotated[Decimal, BeforeValidator(_recusa_ponto_flutuante)]


def _para_decimal(valor: object) -> Decimal:
    if isinstance(valor, bool) or not isinstance(valor, (int, float, str, Decimal)):
        raise ValorInvalido(f"'{valor}' não é um número.")
    texto = repr(valor) if isinstance(valor, float) else str(valor)
    texto = texto.replace(SIMBOLO_DA_MOEDA, "").strip()
    if "," in texto:
        texto = texto.replace(".", "").replace(",", ".")
    try:
        numero = Decimal(texto)
    except InvalidOperation as erro:
        raise ValorInvalido(f"'{valor}' não é um número.") from erro
    if not numero.is_finite():
        raise ValorInvalido(f"'{valor}' não é um número.")
    return numero


def sem_zeros_a_direita(valor: Decimal) -> Decimal:
    inteiro = valor.to_integral_value()
    return inteiro.quantize(Decimal(1)) if valor == inteiro else valor.normalize()


def dinheiro(valor: object) -> Decimal:
    """Preço que entra (célula da planilha ou resposta dela), em centavos."""
    return arredondar_centavos(_para_decimal(valor))


def quantidade(valor: object) -> Decimal:
    """Quantidade que entra, sem ruído de ponto flutuante."""
    return sem_zeros_a_direita(_para_decimal(valor).quantize(MENOR_QUANTIDADE, rounding=ROUND_HALF_UP))


def arredondar_centavos(valor: Decimal) -> Decimal:
    return valor.quantize(CENTAVO, rounding=ROUND_HALF_UP)


def formatar_reais(valor: Decimal) -> str:
    milhares = f"{arredondar_centavos(valor):,.2f}"
    return f"{SIMBOLO_DA_MOEDA} " + milhares.replace(",", "#").replace(".", ",").replace("#", ".")


def formatar_numero(valor: Decimal) -> str:
    return f"{sem_zeros_a_direita(valor):f}".replace(".", ",")
