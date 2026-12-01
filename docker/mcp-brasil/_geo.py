"""Tabelas e consultas geográficas compartilhadas (UF, códigos IBGE)."""

from __future__ import annotations

import asyncio
import time
import unicodedata

from mcp_brasil._shared.http_client import http_get

UF_IBGE = {
    "RO": 11, "AC": 12, "AM": 13, "RR": 14, "PA": 15, "AP": 16, "TO": 17,
    "MA": 21, "PI": 22, "CE": 23, "RN": 24, "PB": 25, "PE": 26, "AL": 27,
    "SE": 28, "BA": 29, "MG": 31, "ES": 32, "RJ": 33, "SP": 35, "PR": 41,
    "SC": 42, "RS": 43, "MS": 50, "MT": 51, "GO": 52, "DF": 53,
}
IBGE_UF = {code: uf for uf, code in UF_IBGE.items()}

_MUNICIPIOS_URL = "https://servicodados.ibge.gov.br/api/v1/localidades/municipios"
_MUNICIPIOS_TTL = 7 * 24 * 3600
_municipios: list[dict] | None = None
_municipios_at = 0.0
_municipios_lock = asyncio.Lock()


def dobrar(value: object) -> str:
    """Maiúsculas sem acento, para comparar nomes de municípios/UFs."""
    return unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode().upper().strip()


def uf_sigla(value: str | None) -> str | None:
    """Aceita sigla ('rj') ou código IBGE ('33') e devolve a sigla."""
    if not value:
        return value
    text = str(value).strip().upper()
    if text.isdigit():
        return IBGE_UF.get(int(text), text)
    return text


def _uf_do_municipio(item: dict) -> str | None:
    return (((item.get("microrregiao") or {}).get("mesorregiao") or {}).get("UF") or {}).get("sigla")


async def municipios() -> list[dict]:
    """Lista oficial de municípios do IBGE, em cache por uma semana."""
    global _municipios, _municipios_at
    async with _municipios_lock:
        if _municipios is None or time.time() - _municipios_at > _MUNICIPIOS_TTL:
            payload = await http_get(_MUNICIPIOS_URL)
            if isinstance(payload, list) and payload:
                _municipios, _municipios_at = payload, time.time()
    return _municipios or []


async def municipio_por_codigo(codigo: str | int) -> tuple[str | None, str | None]:
    """Nome e UF do município pelo código IBGE de 7 dígitos ou CNES de 6 dígitos."""
    code = str(codigo).strip()
    if not code.isdigit() or len(code) not in (6, 7):
        return None, None
    for item in await municipios():
        if str(item.get("id", ""))[: len(code)] == code:
            return item.get("nome"), _uf_do_municipio(item)
    return None, None
