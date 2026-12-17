"""Normalização de unidades para uma unidade base: kg, L ou un (CA-02b, CA-02c)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from cardapio.decimais import quantidade
from cardapio.erros import EntradaInvalida

Base = Literal["kg", "L", "un"]

UNIDADE_CONTADA = "un"
# Unidade escrita na planilha -> (unidade base, quanto vale na base).
MEDIDAS: dict[str, tuple[Base, Decimal]] = {
    "kg": ("kg", Decimal(1)),
    "g": ("kg", Decimal("0.001")),
    "l": ("L", Decimal(1)),
    "ml": ("L", Decimal("0.001")),
}
_NUMERO_E_MEDIDA = r"(\d+(?:[.,]\d+)?)\s*(kg|g|l|ml)"
# "balde 2kg", "un 500g": o nome da embalagem e o que vem dentro dela.
_EMBALAGEM = re.compile(rf"[^\W\d_]+\s+{_NUMERO_E_MEDIDA}")
_TAMANHO = re.compile(_NUMERO_E_MEDIDA)


class UnidadeDesconhecida(EntradaInvalida):
    pass


@dataclass(frozen=True)
class Unidade:
    base: Base
    # Quanto uma unidade da planilha vale na unidade base.
    fator: Decimal
    # "un" sem peso nem volume: não dá para derivar custo por kg ou L (CA-02c).
    sem_gramatura: bool = False


def _limpar(texto: object) -> str:
    return " ".join(texto.split()).casefold() if isinstance(texto, str) else ""


def _medida(numero: str, medida: str, original: object) -> Unidade:
    base, valor_na_base = MEDIDAS[medida]
    fator = quantidade(numero) * valor_na_base
    if fator <= 0:
        raise UnidadeDesconhecida(f"Não entendi a unidade '{original}': o tamanho precisa ser maior que zero.")
    return Unidade(base, fator)


def interpretar_unidade(texto: object) -> Unidade:
    """Unidade como está na planilha: `kg`, `ml`, `un`, `balde 2kg`, `un 500ml`."""
    limpo = _limpar(texto)
    if limpo == UNIDADE_CONTADA:
        return Unidade("un", Decimal(1), sem_gramatura=True)
    if limpo in MEDIDAS:
        return Unidade(*MEDIDAS[limpo])
    embalagem = _EMBALAGEM.fullmatch(limpo)
    if not embalagem:
        raise UnidadeDesconhecida(f"Não entendi a unidade '{texto}'.")
    return _medida(embalagem[1], embalagem[2], texto)


def interpretar_tamanho(texto: object) -> Unidade:
    """Tamanho de embalagem que ela informa: `1 kg`, `500g`, `400 ml`."""
    tamanho = _TAMANHO.fullmatch(_limpar(texto))
    if not tamanho:
        raise UnidadeDesconhecida(
            f"Não entendi o tamanho '{texto}'. Preciso do peso ou do volume, como '1 kg', '500 g' ou '400 ml'."
        )
    return _medida(tamanho[1], tamanho[2], texto)
